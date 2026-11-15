// Kernels de la parte densa del ciclo de espejo, por lotes de B flujos. Se compilan con NVRTC
// al arrancar (feature `gpu`). Cada fórmula reproduce la de la CPU:
//   chaos_engine.rs (stretch_and_fold, collapse_from_potentials, modulate_vital_forces),
//   hdc_memory.rs (read_byte, probe_hypothetical_read, absorb_*), trainer.rs (fuerzas vitales)
//   y la parte de la proyección de apply_local_plasticity_full.
// Con B = 1 el resultado coincide con la CPU salvo el orden de las sumas en coma flotante.
// Con B > 1, lo compartido (nodos, tensión, proyección) se actualiza en orden de flujo, salvo
// las filas de la proyección, que usan atomicCAS (orden no determinista: solo para medir).

typedef unsigned char u8;
typedef unsigned long long u64;

#define D 8192
#define MASK (D - 1)
#define V 256
#define PROJ 1024
#define NC 64
#define K 10
#define CT 512
#define PER (D / CT)
#define NODE_BLOCK 256
#define NODE_CHUNKS (D / NODE_BLOCK)
#define TAU 6.283185307179586
#define INFINITY __int_as_float(0x7f800000)


__device__ __forceinline__ float squash(float v) { return v / fmaxf(1.0f + fabsf(v) * 0.35f, 1.0f); }
__device__ __forceinline__ double fractd(double x) { return x - floor(x); }
__device__ __forceinline__ double rem_tau(double x) { double r = fmod(x, TAU); return r < 0.0 ? r + TAU : r; }

__device__ float block_sum(float v, float* tmp) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) tmp[w] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < (int)(blockDim.x >> 5); ++i) r += tmp[i];
    __syncthreads();
    return r;
}

struct Streams {
    float *ctx, *ngram_a, *ngram_b, *inertial, *cmean, *centered, *prestate, *phasebuf;  // B x D
    float *chain;                         // B x K x D
    double *driver, *phase, *lambda;      // B x K
    float *cpar;                          // B x K x 8: shift, gain, phase_cos, expl, base_sin, base_cos
    float *sub_u, *wave;                  // B x K x V
    int *cand;                            // B x K
    float *pot, *emp;                     // B x V
    float *sims;                          // B x NC
    double *mean_phase, *coupling;        // B
    float *sc;                            // B x 16 escalares (ver SC_*)
    u8 *prev, *target, *emitted;          // B
    int *dom, *winner, *depth;            // B, B, B x 3
};
#define SC_TURB 0
#define SC_SYNC 1
#define SC_SURPRISE 2
#define SC_COMPRESS 3
#define SC_MIRROR 4
#define SC_CTXNORM 5
#define SC_BESTSIM 6
#define SC_MEANSIM 7
#define SC_RATE 8
#define SC_FRICTION 9
#define SC_CURIOSITY 10
#define SC_SYNCREW 11
#define SC_GAIN 12
#define SC_LR 13
#define SC_ANTI 14

struct Shared {
    float *basis, *projR, *nodes, *node_norm, *norm_part, *tension;
    int *node_count, *node_list;
};

// 0. Fase media de Kuramoto de las 10 cadenas, antes de moverlas (un hilo por flujo).
extern "C" __global__ void k_prep(Streams st, int B) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= B) return;
    double ss = 0.0, cc = 0.0;
    for (int k = 0; k < K; ++k) { double p = st.phase[s * K + k]; ss += sin(p); cc += cos(p); }
    st.mean_phase[s] = rem_tau(atan2(ss, cc));
}

// 1. Parte escalar de cada cadena (f64) y sub-mapa logístico de 256 pasos: un hilo por cadena.
extern "C" __global__ void k_submap(Streams st, int B, const double* c_base_lambda, const double* c_turb_sin) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= B * K) return;
    int s = c / K, k = c % K;
    float turb = st.sc[s * 16 + SC_TURB];
    double coupling = st.coupling[s];
    // |sin((k+1)*0.73)| viene precalculado de la CPU: el seno de CUDA puede diferir en el ultimo bit.
    double turb_shift = ((double)turb * 0.18) * c_turb_sin[k];
    double lambda = fmin(fmax(c_base_lambda[k] + turb_shift, 3.571), 3.9995);
    st.lambda[c] = lambda;
    double be = ((double)st.prev[s] + 0.5) / 256.0;
    double u = st.driver[c];
    double lg = lambda * u * (1.0 - u);
    double bk = u < 0.5 ? 2.0 * u : 2.0 * (1.0 - u);
    double nu = fractd(0.68 * lg + 0.22 * bk + 0.10 * be);
    if (nu <= 1e-6 || nu >= 0.999999) nu = fractd(be * 0.61803398875 + (double)k * 0.083);
    st.driver[c] = nu;
    double nf = 0.15 + (double)k * 0.025 * (1.0 + (double)turb);
    double pull = coupling * sin(st.mean_phase[s] - st.phase[c]);
    double ph = rem_tau(st.phase[c] + nf + pull + (nu - 0.5) * (double)turb * 0.8);
    st.phase[c] = ph;
    float* par = st.cpar + (size_t)c * 8;
    int shift = (((int)(nu * 127.0)) + k * 7 + 1) & MASK;
    par[0] = (float)shift;
    par[1] = (1.05f + 0.35f * turb) * ((float)lambda / 3.8f);
    par[2] = (float)cos(ph) * 0.15f;
    float lr = (float)((lambda - 3.57) / 0.43);
    par[3] = fminf(fmaxf(0.12f + 0.95f * turb * (0.6f + 0.8f * lr), 0.05f), 1.40f);
    par[4] = (float)sin(ph);
    par[5] = (float)cos(ph);
    double lu = nu;
    float* out = st.sub_u + (size_t)c * V;
    for (int b = 0; b < V; ++b) {
        lu = fractd(lambda * lu * (1.0 - lu));
        if (lu <= 1e-5 || lu >= 0.99999) lu = fractd(((double)b + 1.0) * 0.00390625 + nu + (double)k * 0.097);
        out[b] = (float)lu;
    }
}

__device__ __forceinline__ float chaos_cell(float g, float pc, float si, float ci, float inf_, float sf, float cf) {
    float st = g * (0.55f * si + 0.30f * ci + 0.10f * inf_ + 0.05f * sf);
    float f = st > 1.0f ? 2.0f - st : (st < -1.0f ? -2.0f - st : st);
    float v = f + pc * cf;
    return v / (1.0f + fabsf(v) * 0.35f);
}

// 2. Estirar y plegar en D = 8192 y onda de 256 canales: un bloque por (flujo, cadena).
extern "C" __global__ void k_chains(Streams st, const float* c_byte_sin) {
    int c = blockIdx.x, s = c / K, k = c % K, tid = threadIdx.x;
    float* state = st.chain + (size_t)c * D;
    const float* ctx = st.ctx + (size_t)s * D;
    const float* in = st.inertial + (size_t)s * D;
    const float* par = st.cpar + (size_t)c * 8;
    int shift = (int)par[0], split = D - shift;
    float g = par[1], pc = par[2], expl = par[3], bsin = par[4], bcos = par[5];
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
            state[i] = chaos_cell(g, pc, old_i[j], ctx[i], in[fi], old_f[j], ctx[fi]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        int i = tid + j * CT;
        if (i >= split) {
            int fj = i - split;
            state[i] = chaos_cell(g, pc, old_i[j], ctx[i], in[fj], state[fj], ctx[fj]);
        }
    }
    __syncthreads();
    __shared__ float wv[V];
    __shared__ int wi[V];
    if (tid < V) {
        int b = tid;
        float res = (state[(b * 31 + k * 13) & MASK] + state[(b * 29 + k * 7 + shift) & MASK]) * 0.25f * expl;
        float pert = (st.sub_u[(size_t)c * V + b] - 0.5f) * 2.2f * expl;
        float pm = (bcos - bsin * c_byte_sin[b]) * expl * 0.35f;
        float w = st.pot[(size_t)s * V + b] + pert + pm + res;
        st.wave[(size_t)c * V + b] = w;
        wv[b] = w; wi[b] = b;
    }
    __syncthreads();
    for (int o = V / 2; o > 0; o >>= 1) {
        if (tid < o && (wv[tid + o] > wv[tid] || (wv[tid + o] == wv[tid] && wi[tid + o] < wi[tid]))) {
            wv[tid] = wv[tid + o]; wi[tid] = wi[tid + o];
        }
        __syncthreads();
    }
    if (tid == 0) st.cand[c] = wi[0];
}

// 3. Colapso por interferencia, voto, sincronía y cadena dominante: un bloque de 256 por flujo.
extern "C" __global__ void k_collapse(Streams st) {
    int s = blockIdx.x, b = threadIdx.x;
    __shared__ float cs[K], sn[K];
    __shared__ float sv[V];
    __shared__ int si[V];
    if (b < K) { double ph = st.phase[s * K + b]; cs[b] = (float)cos(ph); sn[b] = (float)sin(ph); }
    __syncthreads();
    float re = 0.f, im = 0.f, lin = 0.f;
    for (int k = 0; k < K; ++k) {
        float a = st.wave[((size_t)s * K + k) * V + b];
        re += a * cs[k]; im += a * sn[k]; lin += a;
    }
    float score = 0.65f * (lin / (float)K) + 0.35f * (sqrtf(re * re + im * im) / (float)K);
    sv[b] = score; si[b] = b;
    __syncthreads();
    for (int o = V / 2; o > 0; o >>= 1) {
        if (b < o && (sv[b + o] > sv[b] || (sv[b + o] == sv[b] && si[b + o] < si[b]))) { sv[b] = sv[b + o]; si[b] = si[b + o]; }
        __syncthreads();
    }
    if (b == 0) {
        int best = si[0];
        int dom = 0; float m = -INFINITY;
        for (int k = 0; k < K; ++k) { float a = st.wave[((size_t)s * K + k) * V + best]; if (a > m) { m = a; dom = k; } }
        double ps = 0.0, pc = 0.0;
        int maxv = 0;
        for (int k = 0; k < K; ++k) {
            double ph = st.phase[s * K + k]; ps += sin(ph); pc += cos(ph);
            int n = 0; for (int q = 0; q < K; ++q) n += st.cand[s * K + q] == st.cand[s * K + k];
            if (n > maxv) maxv = n;
        }
        float kr = (float)(sqrt(ps * ps + pc * pc) / (double)K);
        float vc = (float)maxv / (float)K;
        st.sc[s * 16 + SC_SYNC] = fminf(fmaxf(0.45f * kr + 0.55f * vc, 0.f), 1.f);
        st.emitted[s] = (u8)best;
        st.dom[s] = dom;
    }
}

// 4. No-Drop de las 9 cadenas, re-lectura hipotética y lectura del byte real: un bloque por flujo.
extern "C" __global__ void k_read(Streams st, Shared sh, int parity) {
    int s = blockIdx.x, tid = threadIdx.x;
    __shared__ float tmp[32];
    int dom = st.dom[s];
    u8 x = st.target[s], prev = st.prev[s], em = st.emitted[s];
    float* ctx = st.ctx + (size_t)s * D;
    const float* ng_old = (parity ? st.ngram_b : st.ngram_a) + (size_t)s * D;
    float* ng_new = (parity ? st.ngram_a : st.ngram_b) + (size_t)s * D;
    float* in = st.inertial + (size_t)s * D;
    float* cm = st.cmean + (size_t)s * D;
    float* cen = st.centered + (size_t)s * D;
    float* pre = st.prestate + (size_t)s * D;
    const float* bx = sh.basis + (size_t)x * D;
    const float* bp = sh.basis + (size_t)prev * D;
    const float* be = sh.basis + (size_t)em * D;
    float md = 0.f, nn = 0.f, nh = 0.f, cn = 0.f;
    for (int j = 0; j < PER; ++j) {
        int i = tid + j * CT;
        float f = in[i];
        for (int k = 0; k < K; ++k)
            if (k != dom) f = squash(f * 0.9975f + st.chain[((size_t)s * K + k) * D + i] * 0.0025f);
        float ngi = ng_old[(i + 3) & MASK];
        float bpi = bp[(i + 1) & MASK];
        float hyp_ng = squash((ngi * be[i]) * 0.72f + (bpi * be[i]) * 0.28f);
        float new_ng = squash((ngi * bx[i]) * 0.72f + (bpi * bx[i]) * 0.28f);
        float c0 = ctx[i];
        float hyp = squash(0.62f * c0 + 0.28f * hyp_ng + 0.10f * f);
        float c = squash(0.62f * c0 + 0.28f * new_ng + 0.10f * f);
        float m = 0.998f * cm[i] + (1.0f - 0.998f) * c;
        pre[i] = c0;
        ng_new[i] = new_ng; ctx[i] = c; cm[i] = m; cen[i] = c - m; in[i] = f;
        md += c * hyp; nn += c * c; nh += hyp * hyp; cn += (c - m) * (c - m);
    }
    md = block_sum(md, tmp); nn = block_sum(nn, tmp); nh = block_sum(nh, tmp); cn = block_sum(cn, tmp);
    if (tid < V) {
        float* emp = st.emp + (size_t)s * V;
        emp[tid] = emp[tid] * 0.9995f + (tid == x ? 0.0005f : 0.0f);
    }
    if (tid == 0) {
        float na = fmaxf(sqrtf(nn), 1e-8f), nb = fmaxf(sqrtf(nh), 1e-8f);
        st.sc[s * 16 + SC_MIRROR] = fminf(fmaxf(md / (na * nb), -1.f), 1.f);
        st.sc[s * 16 + SC_CTXNORM] = fmaxf(sqrtf(cn), 1e-8f);
    }
}

// 5. Ganador entre los 64 nodos con «conciencia», a partir de sims = centrado · nodos (GEMM).
extern "C" __global__ void k_winner(Streams st, Shared sh, int B) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= B) return;
    float cn = st.sc[s * 16 + SC_CTXNORM];
    int best = 0; float bb = -INFINITY, bs = -INFINITY, sum = 0.f;
    for (int n = 0; n < NC; ++n) {
        float sim = st.sims[(size_t)s * NC + n] / (cn * sh.node_norm[n]);
        sum += fabsf(sim);
        float biased = sim + 3.0f * (1.0f / (float)NC - sh.tension[n]);
        if (biased > bb) { bb = biased; bs = sim; best = n; }
    }
    u8 x = st.target[s];
    float raw = (1.0f - fminf(fmaxf(bs, -1.f), 1.f)) * 0.5f;
    float fs = fmaxf(1.0f - fminf(st.emp[(size_t)s * V + x] * 8.0f, 0.85f), 0.15f);
    float surprise = fminf(fmaxf(0.55f * raw + 0.45f * fs, 0.05f), 1.f);
    st.winner[s] = best;
    st.sc[s * 16 + SC_SURPRISE] = surprise;
    st.sc[s * 16 + SC_BESTSIM] = bs;
    st.sc[s * 16 + SC_MEANSIM] = sum / (float)NC;
    st.sc[s * 16 + SC_RATE] = fminf(fmaxf(0.06f * surprise, 0.008f), 0.10f);
}

// 6a. Flujos que ganó cada nodo, en orden de flujo, y tensión (decae 0,999 por victoria de cualquiera).
extern "C" __global__ void k_group(Streams st, Shared sh, int B) {
    __shared__ int cnt[NC], off[NC];
    int n = threadIdx.x;
    int c = 0;
    float t = sh.tension[n];
    for (int s = 0; s < B; ++s) {
        int w = st.winner[s] == n;
        c += w;
        t = 0.999f * t + (w ? 0.001f : 0.0f);
    }
    sh.tension[n] = t;
    cnt[n] = c;
    __syncthreads();
    if (n == 0) { int a = 0; for (int i = 0; i < NC; ++i) { off[i] = a; a += cnt[i]; } }
    __syncthreads();
    int o = off[n];
    for (int s = 0; s < B; ++s) if (st.winner[s] == n) sh.node_list[o++] = s;
    sh.node_count[n * 2] = off[n];
    sh.node_count[n * 2 + 1] = cnt[n];
}

// 6b. bundle_weighted de cada nodo con los centrados de sus flujos, en orden; normas parciales.
extern "C" __global__ void k_nodes(Streams st, Shared sh) {
    int n = blockIdx.x, i = blockIdx.y * NODE_BLOCK + threadIdx.x;
    int off = sh.node_count[n * 2], cnt = sh.node_count[n * 2 + 1];
    float v = sh.nodes[(size_t)n * D + i];
    for (int q = 0; q < cnt; ++q) {
        int s = sh.node_list[off + q];
        float r = st.sc[s * 16 + SC_RATE];
        v = squash(v * (1.0f - r) + st.centered[(size_t)s * D + i] * r);
    }
    sh.nodes[(size_t)n * D + i] = v;
    __shared__ float tmp[32];
    float sq = block_sum(v * v, tmp);
    if (threadIdx.x == 0) sh.norm_part[n * NODE_CHUNKS + blockIdx.y] = sq;
}

// 6c. Normas completas de los nodos.
extern "C" __global__ void k_norms(Shared sh) {
    int n = threadIdx.x;
    float a = 0.f;
    for (int c = 0; c < NODE_CHUNKS; ++c) a += sh.norm_part[n * NODE_CHUNKS + c];
    sh.node_norm[n] = fmaxf(sqrtf(a), 1e-8f);
}

// 7. post_sim, fuerzas vitales, residuo y byte descartado al campo inercial (No-Drop),
//    modulación del caos y entrada de la proyección del paso siguiente: un bloque por flujo.
extern "C" __global__ void k_post(Streams st, Shared sh) {
    int s = blockIdx.x, tid = threadIdx.x;
    __shared__ float tmp[32];
    __shared__ float sh_anti_flag;
    int win = st.winner[s];
    u8 x = st.target[s], em = st.emitted[s];
    float* in = st.inertial + (size_t)s * D;
    const float* cen = st.centered + (size_t)s * D;
    const float* ctx = st.ctx + (size_t)s * D;
    const float* node = sh.nodes + (size_t)win * D;
    const float* be = sh.basis + (size_t)em * D;
    float* pb = st.phasebuf + (size_t)s * D;
    float d = 0.f;
    for (int j = 0; j < PER; ++j) { int i = tid + j * CT; d += cen[i] * node[i]; }
    d = block_sum(d, tmp);
    float* sc = st.sc + s * 16;
    if (tid == 0) {
        float cn = sc[SC_CTXNORM];
        float post = d / (cn * sh.node_norm[win]);
        float delta = fmaxf(post - sc[SC_BESTSIM], 0.f);
        float sep = fmaxf(post - sc[SC_MEANSIM], 0.f);
        float comp = fminf(fmaxf(delta * 8.0f + sep * 1.4f, 0.05f), 1.f);
        sc[SC_COMPRESS] = comp;
        float mc = sc[SC_MIRROR];
        float contra = em == x ? 0.f : (1.f - mc) * 0.5f;
        const float* emp = st.emp + (size_t)s * V;
        float pt = fmaxf(emp[x], 1e-6f), pe = fmaxf(emp[em], 1e-6f);
        float div = fminf(fmaxf(fabsf(logf(pt / pe)) * 0.15f, 0.f), 1.f);
        float mism = em == x ? 0.f : 0.42f;
        const int* dep = st.depth + s * 3;
        float syn = 0.f;
        if (em == '}' && dep[0] <= 0) syn = 0.35f;
        else if (em == ')' && dep[1] <= 0) syn = 0.35f;
        else if (em == ']' && dep[2] <= 0) syn = 0.35f;
        float fr = fminf(fmaxf(0.40f * contra + 0.18f * div + mism + syn, 0.f), 1.f);
        float cur = fminf(fmaxf(sc[SC_SURPRISE] * (0.35f + 0.65f * comp) * 1.4f, 0.f), 1.f);
        float align = em == x ? 1.f : fmaxf(mc, 0.f) * 0.45f;
        float syncr = fminf(fmaxf(sc[SC_SYNC] * (0.40f + 0.60f * align), 0.f), 1.f);
        float gain = fminf(fmaxf(0.45f + 0.85f * cur + 1.15f * syncr, 0.1f), 2.5f);
        sc[SC_FRICTION] = fr; sc[SC_CURIOSITY] = cur; sc[SC_SYNCREW] = syncr; sc[SC_GAIN] = gain;
        float fnorm = fminf(fmaxf(1.0f / sqrtf(emp[x] * 25.0f + 0.25f), 0.45f), 1.85f);
        sc[SC_LR] = fminf(fmaxf(0.045f * gain * fnorm, 0.003f), 0.16f);
        sc[SC_ANTI] = fminf(fmaxf(0.035f * fr, 0.f), 0.12f);
        float prev_t = sc[SC_TURB];
        float tt = fminf(fmaxf(0.06f + 0.55f * fr + 0.12f * cur - 0.30f * syncr, 0.03f), 0.85f);
        sc[SC_TURB] = 0.85f * prev_t + 0.15f * tt;
        double tcp = fmin(fmax(0.25 + 0.70 * (double)syncr - 0.35 * (double)fr, 0.10), 0.95);
        st.coupling[s] = 0.88 * st.coupling[s] + 0.12 * tcp;
        sh_anti_flag = em != x ? 1.f : 0.f;
    }
    __syncthreads();
    bool discard = sh_anti_flag > 0.5f;
    for (int j = 0; j < PER; ++j) {
        int i = tid + j * CT;
        float f = squash(in[i] * 0.996f + (cen[i] - node[i]) * 0.004f);
        if (discard) f = squash(f * 0.998f + be[i] * 0.002f);
        in[i] = f;
        pb[(i & 7) * PROJ + (i >> 3)] = 0.70f * ctx[i] + 0.30f * f;
    }
    if (tid == 0) st.prev[s] = x;
}

__device__ void cas_clamp_add(float* p, float add) {
    unsigned int* u = (unsigned int*)p;
    unsigned int old = *u, assumed;
    do {
        assumed = old;
        float nv = fminf(fmaxf(__uint_as_float(assumed) + add, -2.0f), 2.0f);
        old = atomicCAS(u, assumed, __float_as_uint(nv));
    } while (assumed != old);
}

// 8. Plasticidad local de la proyección: fila del byte real y, si falló, la del emitido.
extern "C" __global__ void k_plastic(Streams st, Shared sh) {
    int s = blockIdx.x, tid = threadIdx.x;
    u8 x = st.target[s], em = st.emitted[s];
    float lr = st.sc[s * 16 + SC_LR], anti = st.sc[s * 16 + SC_ANTI];
    const float* pre = st.prestate + (size_t)s * D;
    int rx = x & 7, jx = x >> 3, re = em & 7, je = em >> 3;
    for (int k = tid; k < PROJ; k += blockDim.x) {
        cas_clamp_add(&sh.projR[((size_t)rx * PROJ + k) * 32 + jx], lr * pre[rx + 8 * k] * 0.14f);
    }
    if (em != x) {
        __syncthreads();
        for (int k = tid; k < PROJ; k += blockDim.x)
            cas_clamp_add(&sh.projR[((size_t)re * PROJ + k) * 32 + je], -(anti * pre[re + 8 * k] * 0.08f));
    }
}
