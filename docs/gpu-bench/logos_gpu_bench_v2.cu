// Micro-benchmark de GPU para Project-Logos, versión 2 (prototipo aislado; no forma parte del
// build de Rust). Mismo paso SINTÉTICO por lotes que logos_gpu_bench.cu, reorganizado:
//   - el sub-mapa logístico de 256 pasos (secuencial, f64) va en un kernel con un hilo por cadena;
//   - el coseno de la fase se calcula una vez por cadena, no en cada hilo;
//   - la proyección HDC (256 x 1024 por flujo) y la similitud con los 64 nodos son GEMM (cuBLAS);
//   - los nodos ganadores se actualizan por reducción ordenada por flujo (determinista, sin atómicos),
//     aplicando bundle_weighted flujo a flujo en orden, como haría la CPU en ese mismo orden.
// Volumen de datos y dependencias como en `LogosTrainer::step_mirror_cycle`; los números del
// modelo NO son los reales: sirve para estimar rendimiento, no calidad.
//
// Compilar (consola con vcvars64.bat):
//   nvcc -O3 -arch=sm_86 -o logos_gpu_bench_v2.exe logos_gpu_bench_v2.cu -lcublas

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <chrono>
#include <algorithm>

#define CK(x) do { cudaError_t ck_e_ = (x); if (ck_e_ != cudaSuccess) { \
    printf("CUDA error %s en %s:%d\n", cudaGetErrorString(ck_e_), __FILE__, __LINE__); exit(1);} } while (0)
#define CB(x) do { cublasStatus_t cb_s_ = (x); if (cb_s_ != CUBLAS_STATUS_SUCCESS) { \
    printf("cuBLAS error %d en %s:%d\n", (int)cb_s_, __FILE__, __LINE__); exit(1);} } while (0)

constexpr int D = 8192, V = 256, PROJ = D / 8, NC = 64, K = 10, NCOMP = 11, BRIDGE_WORDS = 4;
constexpr int NT = 8;
__constant__ int c_rows[NT];
const int h_rows[NT] = {256, 8192, 32768, 32768, 65536, 65536, 65536, 131072};
__constant__ float c_decay[NT];
const float h_decay[NT] = {0.997f, 0.998f, 0.9985f, 0.999f, 0.9992f, 0.9994f, 0.9995f, 0.9993f};
constexpr int CT = 512, PER = D / CT;
constexpr int NODE_BLOCK = 256, NODE_CHUNKS = D / NODE_BLOCK;

__device__ __forceinline__ uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
__device__ __forceinline__ float squash(float v) { return v / (1.0f + fabsf(v) * 0.35f); }
__device__ __forceinline__ uint8_t input_byte(int s, int t) {
    return (uint8_t)(32 + (mix64(((uint64_t)s << 32) ^ (uint64_t)t) % 95));
}

struct Streams {
    float *ctx, *ngram, *inertial, *cmean, *centered, *phasebuf;  // B x D
    float *chain;                       // B x K x D
    double *driver, *phase;             // B x K
    float *cpar;                        // B x K x 4: shift, gain, pc, expl
    float *sub_u, *wave;                // B x K x V
    float *hdc, *pot;                   // B x V
    float *sims;                        // B x NC
    float *rate, *cen_norm2;            // B
    uint8_t *emitted, *prev;            // B
    int *dom, *winner;                  // B
    float *scalars;                     // B x 4
};
struct Shared {
    float *basis, *projR, *nodes, *node_norm_part, *tension;
    int *node_count, *node_list;        // NC, B
    float *table[NT];
    float *mix;
};

// 0. (GEMM) hdc[s][r*32+j] = sum_k phasebuf[s][r][k] * projR[r][k][j]   (byte b = r + 8j)

// 1. componentes + mezcla + softmax del mezclador
__global__ void k_scores(Streams st, Shared sh, int t, float* const* tables) {
    int s = blockIdx.x, b = threadIdx.x;
    float hdc = st.hdc[(size_t)s * V + (b & 7) * 32 + (b >> 3)] * (1.0f / 32.0f);
    float p = sh.mix[0] * hdc;
    for (int h = 0; h < NT - 1; ++h) {
        uint64_t row = mix64(((uint64_t)s * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)t << 8) ^ h) % c_rows[h];
        p += sh.mix[1 + h] * tables[h][row * V + b];
    }
    float bridge = 0.f;
    for (int w = 0; w < BRIDGE_WORDS; ++w) {
        uint64_t z = mix64(((uint64_t)s << 20) ^ ((uint64_t)t << 4) ^ w);
        uint64_t r1 = z & 65535, r2 = 65536 | ((z >> 20) & 65535);
        bridge += 0.25f * fminf(tables[NT - 1][r1 * V + b], tables[NT - 1][r2 * V + b]);
    }
    p += sh.mix[8] * bridge;
    st.pot[(size_t)s * V + b] = p;
    __shared__ float red[V];
    red[b] = p; __syncthreads();
    for (int o = V / 2; o > 0; o >>= 1) { if (b < o) red[b] = fmaxf(red[b], red[b + o]); __syncthreads(); }
    float mx = red[0]; __syncthreads();
    red[b] = __expf(p - mx); __syncthreads();
    for (int o = V / 2; o > 0; o >>= 1) { if (b < o) red[b] += red[b + o]; __syncthreads(); }
    if (b == 0) st.scalars[s * 4 + 3] = red[0];
}

// 2. parte escalar de cada cadena (f64, como en CPU) + sub-mapa de 256 pasos: un hilo por cadena
__global__ void k_submap(Streams st, int B) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= B * K) return;
    int s = c / K, k = c % K;
    float turb = st.scalars[s * 4 + 2];
    double lambda = fmin(fmax(3.58 + 0.04 * k + turb * 0.18, 3.571), 3.9995);
    double u = st.driver[c];
    double be = (st.prev[s] + 0.5) / 256.0;
    double lg = lambda * u * (1 - u), bk = u < 0.5 ? 2 * u : 2 * (1 - u);
    double nu = 0.68 * lg + 0.22 * bk + 0.10 * be; nu -= floor(nu);
    if (nu <= 1e-6 || nu >= 0.999999) { nu = be * 0.618 + k * 0.083; nu -= floor(nu); }
    st.driver[c] = nu;
    double ph = st.phase[c] + 0.15 + 0.025 * k + (nu - 0.5) * turb * 0.8;
    ph -= 6.283185307179586 * floor(ph / 6.283185307179586);
    st.phase[c] = ph;
    float* par = st.cpar + (size_t)c * 4;
    par[0] = (float)((((int)(nu * 127.0)) + k * 7 + 1) & (D - 1));
    par[1] = (1.05f + 0.35f * turb) * (float)(lambda / 3.8);
    par[2] = (float)cos(ph) * 0.15f;
    par[3] = fminf(fmaxf(0.12f + 0.95f * turb, 0.05f), 1.4f);
    double lu = nu;
    float* out = st.sub_u + (size_t)c * V;
    for (int b = 0; b < V; ++b) {
        lu = lambda * lu * (1 - lu); lu -= floor(lu);
        if (lu <= 1e-5 || lu >= 0.99999) { lu = (b + 1.0) * 0.00390625 + nu + k * 0.097; lu -= floor(lu); }
        out[b] = (float)lu;
    }
}

// 3. stretch & fold en D = 8192 + onda de 256 canales: un bloque por (flujo, cadena)
__global__ void k_chains(Streams st) {
    int c = blockIdx.x, s = c / K, k = c % K, tid = threadIdx.x;
    float* state = st.chain + (size_t)c * D;
    const float* ctx = st.ctx + (size_t)s * D;
    const float* in = st.inertial + (size_t)s * D;
    const float* par = st.cpar + (size_t)c * 4;
    int shift = (int)par[0], split = D - shift;
    float gain = par[1], pc = par[2], expl = par[3];
    float old_i[PER], old_f[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        int i = tid + j * CT;
        old_i[j] = state[i];
        old_f[j] = i < split ? state[i + shift] : 0.f;
    }
    __syncthreads();
#pragma unroll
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
#pragma unroll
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
    if (tid < V) {
        int b = tid;
        float res = (state[(b * 31 + k * 13) & (D - 1)] + state[(b * 29 + k * 7 + shift) & (D - 1)]) * 0.25f * expl;
        float w = st.pot[(size_t)s * V + b] + (st.sub_u[(size_t)c * V + b] - 0.5f) * 2.2f * expl + res;
        st.wave[(size_t)c * V + b] = w;
    }
}

// 4. colapso por interferencia
__global__ void k_collapse(Streams st) {
    int s = blockIdx.x, b = threadIdx.x;
    __shared__ float cs[K], sn[K];
    if (b < K) { double ph = st.phase[s * K + b]; cs[b] = (float)cos(ph); sn[b] = (float)sin(ph); }
    __syncthreads();
    float re = 0, im = 0, lin = 0;
    for (int k = 0; k < K; ++k) {
        float a = st.wave[((size_t)s * K + k) * V + b];
        re += a * cs[k]; im += a * sn[k]; lin += a;
    }
    float score = 0.65f * lin / K + 0.35f * sqrtf(re * re + im * im) / K;
    __shared__ float sv[V]; __shared__ int si[V];
    sv[b] = score; si[b] = b; __syncthreads();
    for (int o = V / 2; o > 0; o >>= 1) {
        if (b < o && (sv[b + o] > sv[b] || (sv[b + o] == sv[b] && si[b + o] < si[b]))) { sv[b] = sv[b + o]; si[b] = si[b + o]; }
        __syncthreads();
    }
    if (b == 0) {
        int best = si[0], dom = 0; float m = -1e30f;
        for (int k = 0; k < K; ++k) { float a = st.wave[((size_t)s * K + k) * V + best]; if (a > m) { m = a; dom = k; } }
        st.emitted[s] = (uint8_t)best;
        st.dom[s] = dom;
    }
}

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

// 5. No-Drop de las 9 cadenas + lectura del byte real + re-lectura hipotética (coseno espejo)
__global__ void k_read_a(Streams st, Shared sh, int t) {
    int s = blockIdx.x, tid = threadIdx.x;
    __shared__ float tmp[32];
    int dom = st.dom[s];
    uint8_t x = input_byte(s, t), prev = st.prev[s], em = st.emitted[s];
    float* ctx = st.ctx + (size_t)s * D;
    float* ng = st.ngram + (size_t)s * D;
    float* in = st.inertial + (size_t)s * D;
    float* cm = st.cmean + (size_t)s * D;
    float* cen = st.centered + (size_t)s * D;
    const float* bx = sh.basis + (size_t)x * D;
    const float* bp = sh.basis + (size_t)prev * D;
    const float* be = sh.basis + (size_t)em * D;
    float md = 0, nn = 0, nh = 0, cn = 0;
#pragma unroll 4
    for (int j = 0; j < PER; ++j) {
        int i = tid + j * CT;
        float f = in[i];
        for (int k = 0; k < K; ++k) if (k != dom) f = squash(f * 0.9975f + st.chain[((size_t)s * K + k) * D + i] * 0.0025f);
        float ngi = ng[(i + 3) & (D - 1)];
        float bpi = bp[(i + 1) & (D - 1)];
        float hyp_ng = squash(ngi * be[i] * 0.72f + bpi * be[i] * 0.28f);
        float new_ng = squash(ngi * bx[i] * 0.72f + bpi * bx[i] * 0.28f);
        float c0 = ctx[i];
        float hyp = squash(0.62f * c0 + 0.28f * hyp_ng + 0.10f * f);
        float c = squash(0.62f * c0 + 0.28f * new_ng + 0.10f * f);
        float m = 0.998f * cm[i] + 0.002f * c;
        ng[i] = new_ng; ctx[i] = c; cm[i] = m; cen[i] = c - m; in[i] = f;
        md += c * hyp; nn += c * c; nh += hyp * hyp; cn += (c - m) * (c - m);
    }
    md = block_sum(md, tmp); nn = block_sum(nn, tmp); nh = block_sum(nh, tmp); cn = block_sum(cn, tmp);
    if (tid == 0) { st.scalars[s * 4 + 1] = md * rsqrtf(nn * nh + 1e-12f); st.cen_norm2[s] = cn; }
}

// 6. (GEMM) sims[s][n] = dot(centered[s], nodes[n])

// 7. ganador con "conciencia" (tensión compartida, leída del paso anterior): un hilo por flujo
__global__ void k_winner(Streams st, Shared sh, int B) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= B) return;
    float inv = rsqrtf(st.cen_norm2[s] + 1e-8f);
    int best = 0; float bb = -1e30f, bs = 0;
    for (int n = 0; n < NC; ++n) {
        float nrm = 0; for (int c = 0; c < NODE_CHUNKS; ++c) nrm += sh.node_norm_part[n * NODE_CHUNKS + c];
        float sim = st.sims[(size_t)s * NC + n] * inv * rsqrtf(nrm + 1e-8f);
        float biased = sim + 3.0f * (1.0f / NC - sh.tension[n]);
        if (biased > bb) { bb = biased; bs = sim; best = n; }
    }
    float surprise = fminf(fmaxf(0.55f * (1 - bs) * 0.5f + 0.2f, 0.05f), 1.f);
    st.winner[s] = best;
    st.rate[s] = fminf(fmaxf(0.06f * surprise, 0.008f), 0.1f);
    st.scalars[s * 4 + 0] = surprise;
}

// 8a. lista de flujos por nodo, en orden de flujo (determinista): un hilo por nodo
__global__ void k_group(Streams st, Shared sh, int B) {
    __shared__ int cnt[NC], off[NC];
    int n = threadIdx.x;
    int c = 0;
    for (int s = 0; s < B; ++s) c += st.winner[s] == n;
    cnt[n] = c; __syncthreads();
    if (n == 0) { int a = 0; for (int i = 0; i < NC; ++i) { off[i] = a; a += cnt[i]; } }
    __syncthreads();
    int o = off[n];
    for (int s = 0; s < B; ++s) if (st.winner[s] == n) sh.node_list[o++] = s;
    sh.node_count[n] = off[n] * 65536 + cnt[n];  // (offset, cuenta) empaquetados
    sh.tension[n] = sh.tension[n] * powf(0.999f, (float)B / NC) + 0.001f * cnt[n] * NC / (float)B;
}

// 8b. bundle_weighted de cada nodo con los centrados de sus flujos, en orden; normas parciales
__global__ void k_nodes(Streams st, Shared sh) {
    int n = blockIdx.x, i = blockIdx.y * NODE_BLOCK + threadIdx.x;
    int packed = sh.node_count[n], off = packed >> 16, cnt = packed & 0xFFFF;
    float v = sh.nodes[(size_t)n * D + i];
    for (int q = 0; q < cnt; ++q) {
        int s = sh.node_list[off + q];
        float r = st.rate[s];
        v = squash(v * (1 - r) + st.centered[(size_t)s * D + i] * r);
    }
    sh.nodes[(size_t)n * D + i] = v;
    __shared__ float tmp[32];
    float sq = block_sum(v * v, tmp);
    if (threadIdx.x == 0) sh.node_norm_part[n * NODE_CHUNKS + blockIdx.y] = sq;
}

// 9. residuo al campo inercial, byte emitido descartado (No-Drop) y entrada de la proyección del paso siguiente
__global__ void k_read_b(Streams st, Shared sh, int t) {
    int s = blockIdx.x, tid = threadIdx.x;
    uint8_t x = input_byte(s, t), em = st.emitted[s];
    int win = st.winner[s];
    float* in = st.inertial + (size_t)s * D;
    const float* cen = st.centered + (size_t)s * D;
    const float* ctx = st.ctx + (size_t)s * D;
    const float* node = sh.nodes + (size_t)win * D;
    const float* be = sh.basis + (size_t)em * D;
    float* pb = st.phasebuf + (size_t)s * D;
#pragma unroll 4
    for (int j = 0; j < PER; ++j) {
        int i = tid + j * CT;
        float f = squash(in[i] * 0.996f + (cen[i] - node[i]) * 0.004f);
        if (em != x) f = squash(f * 0.998f + be[i] * 0.002f);
        in[i] = f;
        pb[(i & 7) * PROJ + (i >> 3)] = 0.7f * ctx[i] + 0.3f * f;
    }
    if (tid == 0) st.prev[s] = x;
}

__device__ void cas_update(float* p, float decay, float add, float lo, float hi) {
    unsigned int* u = (unsigned int*)p;
    unsigned int old = *u, assumed;
    do {
        assumed = old;
        float nv = fminf(fmaxf(__uint_as_float(assumed) * decay + add, lo), hi);
        old = atomicCAS(u, assumed, __float_as_uint(nv));
    } while (assumed != old);
}

// 10. plasticidad local (proyección con atómicos, tablas con CAS = misma fórmula con clamp)
__global__ void k_plastic(Streams st, Shared sh, int t, float* const* tables) {
    int s = blockIdx.x, tid = threadIdx.x;
    uint8_t x = input_byte(s, t), em = st.emitted[s];
    float gain = fminf(fmaxf(0.45f + 0.85f * st.scalars[s * 4 + 0], 0.1f), 2.5f);
    float lr = fminf(fmaxf(0.045f * gain, 0.003f), 0.16f);
    float anti = em != x ? 0.035f * 0.5f : 0.f;
    const float* state = st.ctx + (size_t)s * D;
    for (int k = tid; k < PROJ; k += blockDim.x) {
        atomicAdd(&sh.projR[((x & 7) * PROJ + k) * 32 + (x >> 3)], lr * state[(x & 7) + 8 * k] * 0.14f);
        if (em != x) atomicAdd(&sh.projR[((em & 7) * PROJ + k) * 32 + (em >> 3)], -anti * state[(em & 7) + 8 * k] * 0.08f);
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
    if (tid == 0) {
        float fr = em != x ? 0.42f + 0.4f * (1 - st.scalars[s * 4 + 1]) * 0.5f : 0.f;
        st.scalars[s * 4 + 2] = 0.85f * st.scalars[s * 4 + 2] + 0.15f * fminf(fmaxf(0.06f + 0.55f * fr, 0.03f), 0.85f);
    }
}

__global__ void k_fill(float* p, size_t n, uint64_t seed, float scale) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = ((float)(mix64(seed ^ i) & 0xFFFF) / 32768.0f - 1.0f) * scale;
}
void fill(float* p, size_t n, uint64_t seed, float scale) { k_fill<<<(unsigned)((n + 255) / 256), 256>>>(p, n, seed, scale); }
static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s, %d SMs, L2 %d KB\n", prop.name, prop.multiProcessorCount, prop.l2CacheSize / 1024);
    cublasHandle_t cb; CB(cublasCreate(&cb));
    bool tf32 = getenv("LOGOS_TF32") != nullptr;
    if (tf32) CB(cublasSetMathMode(cb, CUBLAS_TF32_TENSOR_OP_MATH));
    printf("GEMM: %s\n", tf32 ? "TF32 (tensor cores)" : "FP32");

    Shared sh;
    CK(cudaMalloc(&sh.basis, (size_t)V * D * 4)); fill(sh.basis, (size_t)V * D, 1, 1.f);
    CK(cudaMalloc(&sh.projR, (size_t)PROJ * V * 4)); fill(sh.projR, (size_t)PROJ * V, 2, 0.015f);
    CK(cudaMalloc(&sh.nodes, (size_t)NC * D * 4)); fill(sh.nodes, (size_t)NC * D, 3, 1.f);
    CK(cudaMalloc(&sh.node_norm_part, NC * NODE_CHUNKS * 4));
    std::vector<float> np(NC * NODE_CHUNKS, (float)D / NODE_CHUNKS / 3.f);
    CK(cudaMemcpy(sh.node_norm_part, np.data(), np.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&sh.tension, NC * 4));
    std::vector<float> tn(NC, 1.f / NC); CK(cudaMemcpy(sh.tension, tn.data(), NC * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&sh.node_count, NC * 4));
    for (int h = 0; h < NT; ++h) { size_t n = (size_t)h_rows[h] * V; CK(cudaMalloc(&sh.table[h], n * 4)); fill(sh.table[h], n, 10 + h, 2.f); }
    float** d_tables; CK(cudaMalloc(&d_tables, sizeof(float*) * NT));
    CK(cudaMemcpy(d_tables, sh.table, sizeof(float*) * NT, cudaMemcpyHostToDevice));
    CK(cudaMemcpyToSymbol(c_rows, h_rows, sizeof(h_rows)));
    CK(cudaMemcpyToSymbol(c_decay, h_decay, sizeof(h_decay)));
    float hmix[NCOMP] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 0.f, -1.f};
    CK(cudaMalloc(&sh.mix, sizeof(hmix))); CK(cudaMemcpy(sh.mix, hmix, sizeof(hmix), cudaMemcpyHostToDevice));

    size_t per_stream = ((size_t)6 * D + (size_t)K * D + (size_t)2 * K * V + 2 * V + NC) * 4 + K * 32 + 64;
    printf("Estado por flujo: %.1f KB\n", per_stream / 1024.0);
    int Bs[] = {1, 8, 32, 128, 256, 512, 1024, 2048, 4096, 8192};
    printf("      B   us/paso   us/byte-flujo   bytes/s totales   [proj scores submap chains collapse read_a sims winner group nodes read_b plastic] us\n");
    for (int B : Bs) {
        size_t free_b, tot_b; CK(cudaMemGetInfo(&free_b, &tot_b));
        if (per_stream * B + (256u << 20) > free_b) { printf("  %5d  no cabe (libre %.2f GB)\n", B, free_b / 1e9); break; }
        Streams st;
        CK(cudaMalloc(&st.ctx, (size_t)B * D * 4)); CK(cudaMalloc(&st.ngram, (size_t)B * D * 4));
        CK(cudaMalloc(&st.inertial, (size_t)B * D * 4)); CK(cudaMalloc(&st.cmean, (size_t)B * D * 4));
        CK(cudaMalloc(&st.centered, (size_t)B * D * 4)); CK(cudaMalloc(&st.phasebuf, (size_t)B * D * 4));
        CK(cudaMalloc(&st.chain, (size_t)B * K * D * 4));
        CK(cudaMalloc(&st.driver, (size_t)B * K * 8)); CK(cudaMalloc(&st.phase, (size_t)B * K * 8));
        CK(cudaMalloc(&st.cpar, (size_t)B * K * 16));
        CK(cudaMalloc(&st.sub_u, (size_t)B * K * V * 4)); CK(cudaMalloc(&st.wave, (size_t)B * K * V * 4));
        CK(cudaMalloc(&st.hdc, (size_t)B * V * 4)); CK(cudaMalloc(&st.pot, (size_t)B * V * 4));
        CK(cudaMalloc(&st.sims, (size_t)B * NC * 4));
        CK(cudaMalloc(&st.rate, B * 4)); CK(cudaMalloc(&st.cen_norm2, B * 4));
        CK(cudaMalloc(&st.emitted, B)); CK(cudaMalloc(&st.prev, B));
        CK(cudaMalloc(&st.dom, B * 4)); CK(cudaMalloc(&st.winner, B * 4));
        CK(cudaMalloc(&st.scalars, (size_t)B * 16));
        CK(cudaMalloc(&sh.node_list, B * 4));
        fill(st.ctx, (size_t)B * D, 20, 0.5f); fill(st.ngram, (size_t)B * D, 21, 0.5f);
        fill(st.inertial, (size_t)B * D, 22, 0.2f); CK(cudaMemset(st.cmean, 0, (size_t)B * D * 4));
        fill(st.phasebuf, (size_t)B * D, 24, 0.3f); fill(st.chain, (size_t)B * K * D, 23, 0.5f);
        std::vector<double> hd(B * K); for (int i = 0; i < B * K; ++i) hd[i] = 0.1 + 0.8 * ((i * 0.618033988) - (int)(i * 0.618033988));
        CK(cudaMemcpy(st.driver, hd.data(), B * K * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(st.phase, hd.data(), B * K * 8, cudaMemcpyHostToDevice));
        CK(cudaMemset(st.prev, 32, B)); CK(cudaMemset(st.scalars, 0, (size_t)B * 16));
        const float one = 1.f, zero = 0.f;
        const int NK = 12;
        cudaEvent_t ev[NK + 1]; for (auto& e : ev) CK(cudaEventCreate(&e));
        double ks[NK] = {0};
        auto step = [&](int t, bool timed) {
            int e = 0;
            auto mark = [&]() { if (timed) cudaEventRecord(ev[e]); ++e; };
            mark();
            // hdc^T (32 x B, ld 256) = projR_r^T (32 x 1024) * phasebuf_r^T (1024 x B, ld 8192), 8 fases
            CB(cublasSgemmStridedBatched(cb, CUBLAS_OP_N, CUBLAS_OP_N, 32, B, PROJ, &one,
                                         sh.projR, 32, (long long)PROJ * 32, st.phasebuf, D, PROJ,
                                         &zero, st.hdc, V, 32, 8));
            mark(); k_scores<<<B, V>>>(st, sh, t, d_tables);
            mark(); k_submap<<<(B * K + 127) / 128, 128>>>(st, B);
            mark(); k_chains<<<B * K, CT>>>(st);
            mark(); k_collapse<<<B, V>>>(st);
            mark(); k_read_a<<<B, CT>>>(st, sh, t);
            mark();
            // sims^T (64 x B) = nodes (64 x 8192, fila mayor = op T de col-mayor) * centered^T (8192 x B)
            CB(cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, NC, B, D, &one, sh.nodes, D, st.centered, D, &zero, st.sims, NC));
            mark(); k_winner<<<(B + 127) / 128, 128>>>(st, sh, B);
            mark(); k_group<<<1, NC>>>(st, sh, B);
            mark(); k_nodes<<<dim3(NC, NODE_CHUNKS), NODE_BLOCK>>>(st, sh);
            mark(); k_read_b<<<B, CT>>>(st, sh, t);
            mark(); k_plastic<<<B, 128>>>(st, sh, t, d_tables);
            mark();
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
            step(100000 + t, true); CK(cudaEventSynchronize(ev[NK]));
            for (int i = 0; i < NK; ++i) { float ms; cudaEventElapsedTime(&ms, ev[i], ev[i + 1]); ks[i] += ms * 1000.0 / tsteps; }
        }
        CK(cudaGetLastError());
        printf("  %5d  %8.1f   %10.3f      %12.0f      [", B, us, us / B, B * 1e6 / us);
        for (int i = 0; i < NK; ++i) printf("%s%.0f", i ? " " : "", ks[i]);
        printf("]\n");
        for (auto& e : ev) cudaEventDestroy(e);
        cudaFree(st.ctx); cudaFree(st.ngram); cudaFree(st.inertial); cudaFree(st.cmean); cudaFree(st.centered);
        cudaFree(st.phasebuf); cudaFree(st.chain); cudaFree(st.driver); cudaFree(st.phase); cudaFree(st.cpar);
        cudaFree(st.sub_u); cudaFree(st.wave); cudaFree(st.hdc); cudaFree(st.pot); cudaFree(st.sims);
        cudaFree(st.rate); cudaFree(st.cen_norm2); cudaFree(st.emitted); cudaFree(st.prev);
        cudaFree(st.dom); cudaFree(st.winner); cudaFree(st.scalars); cudaFree(sh.node_list);
    }
    cublasDestroy(cb);
    return 0;
}
