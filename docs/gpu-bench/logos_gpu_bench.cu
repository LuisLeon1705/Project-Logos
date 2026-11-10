// Micro-benchmark de GPU para Project-Logos (prototipo aislado; no forma parte del build de Rust).
//
// Mide en esta máquina:
//   1. Latencia de lanzar un kernel vacío y sincronizar, rendimiento de lanzamientos encadenados,
//      lectura de 4 bytes GPU->CPU y lanzamiento de un CUDA Graph.
//   2. Un paso de entrenamiento SINTÉTICO por lotes: B flujos independientes, cada uno con su
//      estado (contexto, ngram, campo inercial, media, 10 cadenas), y tablas compartidas de los
//      tamaños reales (proyección 256x1024, 64 nodos x 8192, 7 horizontes + puente ~411 MB).
//      Hace el mismo volumen de lecturas/escrituras y las mismas dependencias que
//      `LogosTrainer::step_mirror_cycle`, con coeficientes parecidos, pero NO reproduce los
//      números exactos del modelo: sirve para estimar el rendimiento, no la calidad.
//
// Compilar (desde una consola con vcvars64.bat):
//   nvcc -O3 -arch=sm_86 -o logos_gpu_bench.exe logos_gpu_bench.cu
// Ejecutar:
//   logos_gpu_bench.exe            (latencias + barrido de B)

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <chrono>
#include <algorithm>

#define CK(x) do { cudaError_t ck_e_ = (x); if (ck_e_ != cudaSuccess) { \
    printf("CUDA error %s en %s:%d\n", cudaGetErrorString(ck_e_), __FILE__, __LINE__); exit(1);} } while (0)

constexpr int D = 8192;          // HDC_DIM
constexpr int V = 256;           // BYTE_VOCAB
constexpr int PROJ = D / 8;      // PROJ_DIM = 1024
constexpr int NC = 64;           // NUM_CONCEPTS
constexpr int K = 10;            // NUM_CHAINS
constexpr int NCOMP = 11;        // NUM_COMPONENTS
constexpr int BRIDGE_WORDS = 4;  // palabras de la pregunta que votan (sintético)

// Tamaños reales de las tablas (filas de 256 floats).
constexpr int NT = 8;            // 7 horizontes + puente
__constant__ int c_rows[NT];
const int h_rows[NT] = {256, 8192, 32768, 32768, 65536, 65536, 65536, 131072};
__constant__ float c_decay[NT];
const float h_decay[NT] = {0.997f, 0.998f, 0.9985f, 0.999f, 0.9992f, 0.9994f, 0.9995f, 0.9993f};

__device__ __forceinline__ uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
__device__ __forceinline__ float squash(float v) { return v / (1.0f + fabsf(v) * 0.35f); }

// Byte de entrada sintético del flujo s en el paso t (en el entrenamiento real lo da el dataset).
__device__ __forceinline__ uint8_t input_byte(int s, int t) {
    return (uint8_t)(32 + (mix64(((uint64_t)s << 32) ^ (uint64_t)t) % 95));
}

struct Streams {               // estado propio de cada flujo (B copias)
    float *ctx, *ngram, *inertial, *cmean, *centered;  // B x D
    float *chain;              // B x K x D
    double *driver, *phase;    // B x K
    float *wave;               // B x K x V
    float *pot;                // B x V
    float *chain_coh;          // B x K
    uint8_t *emitted, *prev;   // B
    int *winner;               // B
    float *scalars;            // B x 4 (surprise, mirror, turbulence, gain)
};
struct Shared {                // aprendido y compartido por todos los flujos
    float *basis;              // V x D
    float *projT;              // PROJ x V (traspuesta para lecturas coalescentes)
    float *nodes, *node_delta; // NC x D
    float *table[NT];
    float *mix;                // NCOMP
};

// ---------------------------------------------------------------------------------------------
// 1. Puntuaciones de componentes + mezcla (component_scores + mix_components + softmax de update_mixer)
// ---------------------------------------------------------------------------------------------
__global__ void k_scores(Streams st, Shared sh, int t, float * const* tables) {
    int s = blockIdx.x, b = threadIdx.x;
    const float* ctx = st.ctx + (size_t)s * D;
    const float* in = st.inertial + (size_t)s * D;
    // HDC: dot(proj[b], 0.7*ctx + 0.3*inertial) sobre las dimensiones (b&7)+8k
    float hdc = 0.f;
    int ph = b & 7;
    for (int k = 0; k < PROJ; ++k) {
        int d = ph + 8 * k;
        hdc += sh.projT[k * V + b] * (0.7f * ctx[d] + 0.3f * in[d]);
    }
    hdc *= (1.0f / 32.0f);
    // 7 horizontes + puente: una fila de 256 por tabla (índice por hash del historial)
    float comp[NT];
    for (int h = 0; h < NT - 1; ++h) {
        uint64_t row = mix64(((uint64_t)s * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)t << 8) ^ h) % c_rows[h];
        comp[h] = tables[h][row * V + b];
    }
    float bridge = 0.f;
    for (int w = 0; w < BRIDGE_WORDS; ++w) {
        uint64_t z = mix64(((uint64_t)s << 20) ^ ((uint64_t)t << 4) ^ w);
        uint64_t r1 = z & 65535, r2 = 65536 | ((z >> 20) & 65535);
        bridge += 0.25f * fminf(tables[NT - 1][r1 * V + b], tables[NT - 1][r2 * V + b]);
    }
    float p = sh.mix[0] * hdc + sh.mix[8] * bridge;
    for (int h = 0; h < NT - 1; ++h) p += sh.mix[1 + h] * comp[h];
    st.pot[(size_t)s * V + b] = p;
    // softmax del mezclador (reducción de bloque: máximo y suma)
    __shared__ float red[V];
    red[b] = p; __syncthreads();
    for (int o = V / 2; o > 0; o >>= 1) { if (b < o) red[b] = fmaxf(red[b], red[b + o]); __syncthreads(); }
    float mx = red[0]; __syncthreads();
    red[b] = __expf(p - mx); __syncthreads();
    for (int o = V / 2; o > 0; o >>= 1) { if (b < o) red[b] += red[b + o]; __syncthreads(); }
    if (b == 0) st.scalars[s * 4 + 3] = red[0];
}

// ---------------------------------------------------------------------------------------------
// 2. Las 10 cadenas caóticas (stretch_and_fold): un bloque por (flujo, cadena)
// ---------------------------------------------------------------------------------------------
constexpr int CT = 512, PER = D / CT;  // 16 elementos por hilo
__global__ void k_chains(Streams st, int t) {
    int s = blockIdx.x / K, k = blockIdx.x % K, tid = threadIdx.x;
    float* state = st.chain + ((size_t)s * K + k) * D;
    const float* ctx = st.ctx + (size_t)s * D;
    const float* in = st.inertial + (size_t)s * D;
    float turb = st.scalars[s * 4 + 2];
    uint8_t x = st.prev[s];
    __shared__ double sh_u, sh_lambda;
    __shared__ int sh_shift;
    __shared__ double sub_u[V];
    if (tid == 0) {
        double lambda = fmin(fmax(3.58 + 0.04 * k + turb * 0.18, 3.571), 3.9995);
        double u = st.driver[s * K + k];
        double be = (x + 0.5) / 256.0;
        double lg = lambda * u * (1 - u), bk = u < 0.5 ? 2 * u : 2 * (1 - u);
        double nu = 0.68 * lg + 0.22 * bk + 0.10 * be; nu -= floor(nu);
        if (nu <= 1e-6 || nu >= 0.999999) { nu = be * 0.618 + k * 0.083; nu -= floor(nu); }
        st.driver[s * K + k] = nu;
        st.phase[s * K + k] = fmod(st.phase[s * K + k] + 0.15 + 0.025 * k + (nu - 0.5) * turb * 0.8, 6.283185307179586);
        sh_u = nu; sh_lambda = lambda;
        sh_shift = (((int)(nu * 127.0)) + k * 7 + 1) & (D - 1);
        // sub-mapa logístico secuencial de 256 pasos (f64, igual que en CPU): no paraleliza
        double lu = nu;
        for (int b = 0; b < V; ++b) {
            lu = lambda * lu * (1 - lu); lu -= floor(lu);
            if (lu <= 1e-5 || lu >= 0.99999) { lu = (b + 1.0) * 0.00390625 + nu + k * 0.097; lu -= floor(lu); }
            sub_u[b] = lu;
        }
    }
    __syncthreads();
    int shift = sh_shift, split = D - shift;
    float gain = (1.05f + 0.35f * turb) * (float)(sh_lambda / 3.8);
    float pc = (float)cos(st.phase[s * K + k]) * 0.15f;
    // in-place con índice plegado: cabeza (i < split) usa valores viejos; cola usa la cabeza ya nueva
    float old_i[PER], old_f[PER];
    for (int j = 0; j < PER; ++j) {
        int i = tid + j * CT;
        old_i[j] = state[i];
        old_f[j] = i < split ? state[i + shift] : 0.f;
    }
    __syncthreads();
    for (int j = 0; j < PER; ++j) {
        int i = tid + j * CT;
        if (i < split) {
            int fi = i + shift;
            float v = gain * (0.55f * old_i[j] + 0.30f * ctx[i] + 0.10f * in[fi] + 0.05f * old_f[j]);
            v = v > 1.f ? 2.f - v : (v < -1.f ? -2.f - v : v);
            state[i] = squash(v + pc * ctx[fi]);
        }
    }
    __syncthreads();
    for (int j = 0; j < PER; ++j) {
        int i = tid + j * CT;
        if (i >= split) {
            int fj = i - split;
            float v = gain * (0.55f * old_i[j] + 0.30f * ctx[i] + 0.10f * in[fj] + 0.05f * state[fj]);
            v = v > 1.f ? 2.f - v : (v < -1.f ? -2.f - v : v);
            state[i] = squash(v + pc * ctx[fj]);
        }
    }
    __syncthreads();
    // onda de 256 canales
    if (tid < V) {
        int b = tid;
        float expl = fminf(fmaxf(0.12f + 0.95f * turb, 0.05f), 1.4f);
        float res = (state[(b * 31 + k * 13) & (D - 1)] + state[(b * 29 + k * 7 + shift) & (D - 1)]) * 0.25f * expl;
        float w = st.pot[(size_t)s * V + b] + ((float)sub_u[b] - 0.5f) * 2.2f * expl + res;
        st.wave[((size_t)s * K + k) * V + b] = w;
    }
}

// ---------------------------------------------------------------------------------------------
// 3. Colapso por interferencia (collapse_from_potentials): byte emitido y cadena dominante
// ---------------------------------------------------------------------------------------------
__global__ void k_collapse(Streams st) {
    int s = blockIdx.x, b = threadIdx.x;
    float re = 0, im = 0, lin = 0;
    for (int k = 0; k < K; ++k) {
        float a = st.wave[((size_t)s * K + k) * V + b];
        double ph = st.phase[s * K + k];
        re += a * (float)cos(ph); im += a * (float)sin(ph); lin += a;
    }
    float score = 0.65f * lin / K + 0.35f * sqrtf(re * re + im * im) / K;
    __shared__ float sv[V]; __shared__ int si[V];
    sv[b] = score; si[b] = b; __syncthreads();
    for (int o = V / 2; o > 0; o >>= 1) {
        if (b < o && sv[b + o] > sv[b]) { sv[b] = sv[b + o]; si[b] = si[b + o]; }
        __syncthreads();
    }
    if (b == 0) {
        int best = si[0], dom = 0; float m = -1e30f;
        for (int k = 0; k < K; ++k) { float a = st.wave[((size_t)s * K + k) * V + best]; if (a > m) { m = a; dom = k; } }
        st.emitted[s] = (uint8_t)best;
        st.winner[s] = dom;  // temporal: cadena dominante
    }
}

// ---------------------------------------------------------------------------------------------
// 4. No-Drop (9 cadenas al campo inercial) + lectura (read_byte) + re-lectura hipotética + 64 nodos
// ---------------------------------------------------------------------------------------------
__device__ float block_sum(float v, float* tmp) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) tmp[w] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < (int)(blockDim.x >> 5); ++i) r += tmp[i];
    return r;
}

__global__ void k_read(Streams st, Shared sh, int t) {
    int s = blockIdx.x, tid = threadIdx.x;
    __shared__ float tmp[32];
    int dom = st.winner[s];
    uint8_t x = input_byte(s, t), prev = st.prev[s], em = st.emitted[s];
    float* ctx = st.ctx + (size_t)s * D;
    float* ng = st.ngram + (size_t)s * D;
    float* in = st.inertial + (size_t)s * D;
    float* cm = st.cmean + (size_t)s * D;
    float* cen = st.centered + (size_t)s * D;
    const float* bx = sh.basis + (size_t)x * D;
    const float* bp = sh.basis + (size_t)prev * D;
    const float* be = sh.basis + (size_t)em * D;
    float mirror_dot = 0, nn = 0, nh = 0, cen_n = 0;
    for (int j = 0; j < PER; ++j) {
        int i = tid + j * CT;
        // No-Drop: absorber las 9 cadenas no dominantes, en orden, en el campo inercial
        float f = in[i];
        for (int k = 0; k < K; ++k) if (k != dom) f = squash(f * 0.9975f + st.chain[((size_t)s * K + k) * D + i] * 0.0025f);
        // re-lectura hipotética con el byte emitido y lectura real con el byte del flujo
        float ngi = ng[(i + 3) & (D - 1)];   // permutación (bind_permuted shift 3) simplificada
        float hyp_ng = squash(ngi * be[i] * 0.72f + bp[(i + 1) & (D - 1)] * be[i] * 0.28f);
        float new_ng = squash(ngi * bx[i] * 0.72f + bp[(i + 1) & (D - 1)] * bx[i] * 0.28f);
        float c0 = ctx[i];
        float hyp = squash(0.62f * c0 + 0.28f * hyp_ng + 0.10f * f);
        float c = squash(0.62f * c0 + 0.28f * new_ng + 0.10f * f);
        float m = 0.998f * cm[i] + 0.002f * c;
        ng[i] = new_ng; ctx[i] = c; cm[i] = m; cen[i] = c - m; in[i] = f;
        mirror_dot += c * hyp; nn += c * c; nh += hyp * hyp; cen_n += (c - m) * (c - m);
    }
    mirror_dot = block_sum(mirror_dot, tmp);
    nn = block_sum(nn, tmp); nh = block_sum(nh, tmp); cen_n = block_sum(cen_n, tmp);
    // similitud con los 64 nodos (compartidos)
    __shared__ float sims[NC];
    for (int n = 0; n < NC; ++n) {
        const float* node = sh.nodes + (size_t)n * D;
        float acc = 0;
        for (int j = 0; j < PER; ++j) { int i = tid + j * CT; acc += cen[i] * node[i]; }
        acc = block_sum(acc, tmp);
        if (tid == 0) sims[n] = acc * rsqrtf(cen_n + 1e-8f);
    }
    __syncthreads();
    __shared__ int win; __shared__ float rate;
    if (tid == 0) {
        int best = 0; for (int n = 1; n < NC; ++n) if (sims[n] > sims[best]) best = n;
        win = best;
        float surprise = fminf(fmaxf(0.55f * (1 - sims[best]) * 0.5f + 0.2f, 0.05f), 1.f);
        rate = fminf(fmaxf(0.06f * surprise, 0.008f), 0.1f);
        st.scalars[s * 4 + 0] = surprise;
        st.scalars[s * 4 + 1] = mirror_dot * rsqrtf(nn * nh + 1e-12f);
        st.winner[s] = best;
    }
    __syncthreads();
    // actualización del nodo ganador: delta compartido con atómicos (muchos flujos, mismo nodo)
    float* delta = sh.node_delta + (size_t)win * D;
    const float* node = sh.nodes + (size_t)win * D;
    for (int j = 0; j < PER; ++j) {
        int i = tid + j * CT;
        atomicAdd(&delta[i], rate * (cen[i] - node[i]));
        // residuo desplazado al campo inercial + byte emitido descartado (No-Drop)
        float f = squash(in[i] * 0.996f + (cen[i] - node[i]) * 0.004f);
        if (em != x) f = squash(f * 0.998f + be[i] * 0.002f);
        in[i] = f;
    }
    if (tid == 0) st.prev[s] = x;
}

// aplica los deltas acumulados de los nodos (una vez por paso)
__global__ void k_apply_nodes(Shared sh, float inv_b) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)NC * D) {
        float d = sh.node_delta[i];
        if (d != 0.f) { sh.nodes[i] = squash(sh.nodes[i] + d); sh.node_delta[i] = 0.f; }
    }
}

// ---------------------------------------------------------------------------------------------
// 5. Plasticidad local: proyección (2 filas de 1024) y 7 horizontes + puente, con atómicos
// ---------------------------------------------------------------------------------------------
__device__ void cas_update(float* p, float decay, float add, float lo, float hi) {
    // misma semántica que (x*decay + add).clamp(lo, hi), aplicada de forma atómica
    unsigned int* u = (unsigned int*)p;
    unsigned int old = *u, assumed;
    do {
        assumed = old;
        float nv = fminf(fmaxf(__uint_as_float(assumed) * decay + add, lo), hi);
        old = atomicCAS(u, assumed, __float_as_uint(nv));
    } while (assumed != old);
}

__global__ void k_plastic(Streams st, Shared sh, int t, float * const* tables) {
    int s = blockIdx.x, tid = threadIdx.x;
    uint8_t x = input_byte(s, t - 0), em = st.emitted[s];
    float gain = fminf(fmaxf(0.45f + 0.85f * st.scalars[s * 4 + 0], 0.1f), 2.5f);
    float lr = fminf(fmaxf(0.045f * gain, 0.003f), 0.16f);
    float anti = em != x ? 0.035f * 0.5f : 0.f;
    const float* state = st.ctx + (size_t)s * D;  // (en el real: el contexto previo a la lectura)
    for (int k = tid; k < PROJ; k += blockDim.x) {
        atomicAdd(&sh.projT[k * V + x], lr * state[(x & 7) + 8 * k] * 0.14f);
        if (em != x) atomicAdd(&sh.projT[k * V + em], -anti * state[(em & 7) + 8 * k] * 0.08f);
    }
    if (tid < NT - 1) {
        int h = tid;
        uint64_t row = mix64(((uint64_t)s * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)t << 8) ^ h) % c_rows[h];
        cas_update(&tables[h][row * V + x], c_decay[h], lr * (2.f + h), -4.f, 7.f + 2.f * h);
        if (em != x) cas_update(&tables[h][row * V + em], 1.f, -anti * (1.2f + 0.6f * h), -4.f, 7.f + 2.f * h);
    } else if (tid >= 32 && tid < 32 + BRIDGE_WORDS) {
        int w = tid - 32;
        uint64_t z = mix64(((uint64_t)s << 20) ^ ((uint64_t)t << 4) ^ w);
        uint64_t r1 = z & 65535, r2 = 65536 | ((z >> 20) & 65535);
        cas_update(&tables[NT - 1][r1 * V + x], 0.9993f, lr * 5.5f, -4.f, 20.f);
        cas_update(&tables[NT - 1][r2 * V + x], 0.9993f, lr * 5.5f, -4.f, 20.f);
    }
    if (tid == 0) {  // fuerzas vitales -> turbulencia (escalares por flujo)
        float fr = em != x ? 0.42f + 0.4f * (1 - st.scalars[s * 4 + 1]) * 0.5f : 0.f;
        st.scalars[s * 4 + 2] = 0.85f * st.scalars[s * 4 + 2] + 0.15f * fminf(fmaxf(0.06f + 0.55f * fr, 0.03f), 0.85f);
    }
}

__global__ void k_empty() {}

__global__ void k_fill(float* p, size_t n, uint64_t seed, float scale) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = ((float)(mix64(seed ^ i) & 0xFFFF) / 32768.0f - 1.0f) * scale;
}
void fill(float* p, size_t n, uint64_t seed, float scale) {
    k_fill<<<(unsigned)((n + 255) / 256), 256>>>(p, n, seed, scale);
}

static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void latency_tests() {
    printf("== 1. Latencias (driver WDDM) ==\n");
    for (int i = 0; i < 200; ++i) { k_empty<<<1, 1>>>(); CK(cudaDeviceSynchronize()); }
    const int N = 5000;
    std::vector<double> v(N);
    for (int i = 0; i < N; ++i) { double a = now_us(); k_empty<<<1, 1>>>(); CK(cudaDeviceSynchronize()); v[i] = now_us() - a; }
    std::sort(v.begin(), v.end());
    printf("  kernel vacío + sincronizar:          mediana %.1f us  p10 %.1f  p90 %.1f  p99 %.1f\n", v[N / 2], v[N / 10], v[N * 9 / 10], v[N * 99 / 100]);
    double a = now_us();
    for (int i = 0; i < N; ++i) k_empty<<<1, 1>>>();
    CK(cudaDeviceSynchronize());
    printf("  %d kernels vacíos encadenados:     %.2f us por kernel\n", N, (now_us() - a) / N);
    uint8_t* d; uint8_t h[4]; CK(cudaMalloc(&d, 4));
    for (int i = 0; i < N; ++i) { double b = now_us(); CK(cudaMemcpy(h, d, 4, cudaMemcpyDeviceToHost)); v[i] = now_us() - b; }
    std::sort(v.begin(), v.end());
    printf("  copiar 4 bytes GPU->CPU (síncrono):  mediana %.1f us  p90 %.1f\n", v[N / 2], v[N * 9 / 10]);
    // CUDA Graph con 6 kernels vacíos (lo que tendría un paso por byte)
    cudaStream_t s; CK(cudaStreamCreate(&s));
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < 6; ++i) k_empty<<<1, 1, 0, s>>>();
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    for (int i = 0; i < 100; ++i) CK(cudaGraphLaunch(ge, s));
    CK(cudaStreamSynchronize(s));
    for (int i = 0; i < N; ++i) { double b = now_us(); CK(cudaGraphLaunch(ge, s)); CK(cudaStreamSynchronize(s)); v[i] = now_us() - b; }
    std::sort(v.begin(), v.end());
    printf("  grafo de 6 kernels + sincronizar:    mediana %.1f us  p90 %.1f\n", v[N / 2], v[N * 9 / 10]);
    for (int i = 0; i < N; ++i) { double b = now_us(); for (int j = 0; j < 6; ++j) k_empty<<<1, 1, 0, s>>>(); CK(cudaStreamSynchronize(s)); v[i] = now_us() - b; }
    std::sort(v.begin(), v.end());
    printf("  6 kernels sueltos + sincronizar:     mediana %.1f us  p90 %.1f\n", v[N / 2], v[N * 9 / 10]);
    CK(cudaFree(d));
}

int main(int argc, char** argv) {
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    int drv, rt; cudaDriverGetVersion(&drv); cudaRuntimeGetVersion(&rt);
    printf("GPU: %s, %d SMs, L2 %d KB, %.1f GB, driver CUDA %d, runtime %d\n", prop.name, prop.multiProcessorCount,
           prop.l2CacheSize / 1024, prop.totalGlobalMem / 1e9, drv, rt);
    latency_tests();

    Shared sh;
    CK(cudaMalloc(&sh.basis, (size_t)V * D * 4)); fill(sh.basis, (size_t)V * D, 1, 1.f);
    CK(cudaMalloc(&sh.projT, (size_t)PROJ * V * 4)); fill(sh.projT, (size_t)PROJ * V, 2, 0.015f);
    CK(cudaMalloc(&sh.nodes, (size_t)NC * D * 4)); fill(sh.nodes, (size_t)NC * D, 3, 1.f);
    CK(cudaMalloc(&sh.node_delta, (size_t)NC * D * 4)); CK(cudaMemset(sh.node_delta, 0, (size_t)NC * D * 4));
    size_t table_bytes = 0;
    for (int h = 0; h < NT; ++h) {
        size_t n = (size_t)h_rows[h] * V; table_bytes += n * 4;
        CK(cudaMalloc(&sh.table[h], n * 4)); fill(sh.table[h], n, 10 + h, 2.f);
    }
    float** d_tables; CK(cudaMalloc(&d_tables, sizeof(float*) * NT));
    CK(cudaMemcpy(d_tables, sh.table, sizeof(float*) * NT, cudaMemcpyHostToDevice));
    CK(cudaMemcpyToSymbol(c_rows, h_rows, sizeof(h_rows)));
    CK(cudaMemcpyToSymbol(c_decay, h_decay, sizeof(h_decay)));
    float hmix[NCOMP] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 0.f, -1.f};
    CK(cudaMalloc(&sh.mix, sizeof(hmix))); CK(cudaMemcpy(sh.mix, hmix, sizeof(hmix), cudaMemcpyHostToDevice));
    printf("\nTablas compartidas: %.1f MB (+ base 8 MB, nodos 2 MB, proyección 1 MB)\n", table_bytes / 1e6);
    size_t per_stream = ((size_t)5 * D + (size_t)K * D + (size_t)K * V + V) * 4 + K * 16 + 32;
    printf("Estado por flujo: %.1f KB\n\n", per_stream / 1024.0);

    int Bs[] = {1, 8, 32, 128, 256, 512, 1024, 2048, 4096, 8192};
    printf("== 2. Paso sintético por lotes (5 kernels + aplicar nodos por paso) ==\n");
    printf("      B   us/paso   us/byte-flujo   bytes/s totales   [scores chains collapse read nodes plastic] us\n");
    for (int B : Bs) {
        size_t free_b, tot_b; CK(cudaMemGetInfo(&free_b, &tot_b));
        if (per_stream * B > free_b - (256u << 20)) { printf("  %5d  no cabe (libre %.2f GB)\n", B, free_b / 1e9); break; }
        Streams st;
        CK(cudaMalloc(&st.ctx, (size_t)B * D * 4)); CK(cudaMalloc(&st.ngram, (size_t)B * D * 4));
        CK(cudaMalloc(&st.inertial, (size_t)B * D * 4)); CK(cudaMalloc(&st.cmean, (size_t)B * D * 4));
        CK(cudaMalloc(&st.centered, (size_t)B * D * 4)); CK(cudaMalloc(&st.chain, (size_t)B * K * D * 4));
        CK(cudaMalloc(&st.driver, (size_t)B * K * 8)); CK(cudaMalloc(&st.phase, (size_t)B * K * 8));
        CK(cudaMalloc(&st.wave, (size_t)B * K * V * 4)); CK(cudaMalloc(&st.pot, (size_t)B * V * 4));
        CK(cudaMalloc(&st.chain_coh, (size_t)B * K * 4));
        CK(cudaMalloc(&st.emitted, B)); CK(cudaMalloc(&st.prev, B)); CK(cudaMalloc(&st.winner, B * 4));
        CK(cudaMalloc(&st.scalars, (size_t)B * 16));
        fill(st.ctx, (size_t)B * D, 20, 0.5f); fill(st.ngram, (size_t)B * D, 21, 0.5f);
        fill(st.inertial, (size_t)B * D, 22, 0.2f); CK(cudaMemset(st.cmean, 0, (size_t)B * D * 4));
        fill(st.chain, (size_t)B * K * D, 23, 0.5f);
        std::vector<double> hd(B * K); for (int i = 0; i < B * K; ++i) hd[i] = 0.1 + 0.8 * ((i * 0.618033988) - (int)(i * 0.618033988));
        CK(cudaMemcpy(st.driver, hd.data(), B * K * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(st.phase, hd.data(), B * K * 8, cudaMemcpyHostToDevice));
        CK(cudaMemset(st.prev, 32, B)); CK(cudaMemset(st.scalars, 0, (size_t)B * 16));
        cudaEvent_t ev[7]; for (auto& e : ev) CK(cudaEventCreate(&e));
        double ks[6] = {0};
        auto step = [&](int t, bool timed) {
            if (timed) cudaEventRecord(ev[0]);
            k_scores<<<B, V>>>(st, sh, t, d_tables);
            if (timed) cudaEventRecord(ev[1]);
            k_chains<<<B * K, CT>>>(st, t);
            if (timed) cudaEventRecord(ev[2]);
            k_collapse<<<B, V>>>(st);
            if (timed) cudaEventRecord(ev[3]);
            k_read<<<B, CT>>>(st, sh, t);
            if (timed) cudaEventRecord(ev[4]);
            k_apply_nodes<<<NC * D / 256, 256>>>(sh, 1.f / B);
            if (timed) cudaEventRecord(ev[5]);
            k_plastic<<<B, 128>>>(st, sh, t, d_tables);
            if (timed) cudaEventRecord(ev[6]);
        };
        for (int t = 0; t < 20; ++t) step(t, false);
        CK(cudaDeviceSynchronize());
        int steps = B <= 32 ? 2000 : (B <= 512 ? 400 : 100);
        double a = now_us();
        for (int t = 20; t < 20 + steps; ++t) step(t, false);
        CK(cudaDeviceSynchronize());
        double us = (now_us() - a) / steps;
        int tsteps = std::min(steps, 50);
        for (int t = 0; t < tsteps; ++t) {
            step(100000 + t, true); CK(cudaEventSynchronize(ev[6]));
            for (int i = 0; i < 6; ++i) { float ms; cudaEventElapsedTime(&ms, ev[i], ev[i + 1]); ks[i] += ms * 1000.0 / tsteps; }
        }
        CK(cudaGetLastError());
        printf("  %5d  %8.1f   %10.3f      %12.0f      [%.0f %.0f %.0f %.0f %.0f %.0f]\n", B, us, us / B, B * 1e6 / us,
               ks[0], ks[1], ks[2], ks[3], ks[4], ks[5]);
        for (auto& e : ev) cudaEventDestroy(e);
        cudaFree(st.ctx); cudaFree(st.ngram); cudaFree(st.inertial); cudaFree(st.cmean); cudaFree(st.centered);
        cudaFree(st.chain); cudaFree(st.driver); cudaFree(st.phase); cudaFree(st.wave); cudaFree(st.pot);
        cudaFree(st.chain_coh); cudaFree(st.emitted); cudaFree(st.prev); cudaFree(st.winner); cudaFree(st.scalars);
    }
    return 0;
}
