//! Parte densa del ciclo de espejo en la GPU, por lotes de B flujos (feature `gpu`).
//!
//! Prototipo de medición: estado de 8192 dimensiones, 10 cadenas caóticas, colapso, absorción
//! No-Drop, lectura con los 64 nodos y plasticidad de la proyección, con las mismas fórmulas que
//! la CPU (`src/gpu_kernels.cu`). Las dos multiplicaciones de matrices (lectura de la proyección
//! y similitud con los nodos) van por cuBLAS, opcionalmente en los tensor cores (TF32).
//!
//! Las tablas de contexto (8.2 GiB) no caben en los 8 GB de la GPU: se quedan en la CPU, que
//! calcula el resto de componentes y la mezcla a partir de `hdc_readout` y sube las potencias.

use std::sync::Arc;

use anyhow::{Context, Result};
use cudarc::cublas::sys::{cublasMath_t, cublasOperation_t, cublasSetMathMode};
use cudarc::cublas::{CudaBlas, Gemm, GemmConfig, StridedBatchedConfig};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, DeviceRepr, LaunchConfig,
    PushKernelArg, ValidAsZeroBits,
};
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};

use crate::chaos_engine::{BASE_STRETCH_FACTORS, ChaosEngine, NUM_CHAINS};
use crate::hdc_memory::{BYTE_VOCAB, HDC_DIM, HdcMemory, NUM_CONCEPTS, PROJ_DIM};

const KERNELS: &str = include_str!("gpu_kernels.cu");
const D: usize = HDC_DIM;
const V: usize = BYTE_VOCAB;
const K: usize = NUM_CHAINS;
const NC: usize = NUM_CONCEPTS;
const NODE_CHUNKS: usize = D / 256;
/// Índices de `sc` (escalares por flujo), como en el kernel.
pub const SC_TURB: usize = 0;
pub const SC_SYNC: usize = 1;
pub const SC_FRICTION: usize = 9;
pub const SC_CURIOSITY: usize = 10;
pub const SC_SYNCREW: usize = 11;
pub const SC_GAIN: usize = 12;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct StreamsPtrs {
    ctx: u64,
    ngram_a: u64,
    ngram_b: u64,
    inertial: u64,
    cmean: u64,
    centered: u64,
    prestate: u64,
    phasebuf: u64,
    chain: u64,
    driver: u64,
    phase: u64,
    lambda: u64,
    cpar: u64,
    sub_u: u64,
    wave: u64,
    cand: u64,
    pot: u64,
    emp: u64,
    sims: u64,
    mean_phase: u64,
    coupling: u64,
    sc: u64,
    prev: u64,
    target: u64,
    emitted: u64,
    dom: u64,
    winner: u64,
    depth: u64,
}
unsafe impl DeviceRepr for StreamsPtrs {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SharedPtrs {
    basis: u64,
    proj_r: u64,
    nodes: u64,
    node_norm: u64,
    norm_part: u64,
    tension: u64,
    node_count: u64,
    node_list: u64,
}
unsafe impl DeviceRepr for SharedPtrs {}

struct Funcs {
    prep: CudaFunction,
    submap: CudaFunction,
    chains: CudaFunction,
    collapse: CudaFunction,
    read: CudaFunction,
    winner: CudaFunction,
    group: CudaFunction,
    nodes: CudaFunction,
    norms: CudaFunction,
    post: CudaFunction,
    plastic: CudaFunction,
}

/// Estado de un flujo descargado de la GPU (pruebas).
pub struct StreamSnapshot {
    pub ctx: Vec<f32>,
    pub ngram: Vec<f32>,
    pub inertial: Vec<f32>,
    pub cmean: Vec<f32>,
    pub chains: Vec<f32>,
    pub driver: Vec<f64>,
    pub phase: Vec<f64>,
    pub emp: Vec<f32>,
    pub sc: Vec<f32>,
    pub coupling: f64,
}

/// Estado de todos los flujos descargado de una vez (para guardar).
pub struct AllStreams {
    pub ctx: Vec<f32>,
    pub ngram: Vec<f32>,
    pub inertial: Vec<f32>,
    pub cmean: Vec<f32>,
    pub emp: Vec<f32>,
    pub chains: Vec<f32>,
}

/// La parte densa de B flujos en la GPU.
pub struct GpuDense {
    pub b: usize,
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    f: Funcs,
    /// Paridad del doble búfer del n-grama de cada rango de flujos (0: todos o la primera
    /// mitad, 1: la segunda mitad cuando se solapa CPU y GPU).
    parity: [i32; 2],
    st: StreamsPtrs,
    sh: SharedPtrs,
    // Estado por flujo.
    ctx: CudaSlice<f32>,
    ngram_a: CudaSlice<f32>,
    ngram_b: CudaSlice<f32>,
    inertial: CudaSlice<f32>,
    cmean: CudaSlice<f32>,
    centered: CudaSlice<f32>,
    prestate: CudaSlice<f32>,
    phasebuf: CudaSlice<f32>,
    chain: CudaSlice<f32>,
    driver: CudaSlice<f64>,
    phase: CudaSlice<f64>,
    lambda: CudaSlice<f64>,
    cpar: CudaSlice<f32>,
    sub_u: CudaSlice<f32>,
    wave: CudaSlice<f32>,
    cand: CudaSlice<i32>,
    pot: CudaSlice<f32>,
    emp: CudaSlice<f32>,
    sims: CudaSlice<f32>,
    mean_phase: CudaSlice<f64>,
    coupling: CudaSlice<f64>,
    sc: CudaSlice<f32>,
    prev: CudaSlice<u8>,
    target: CudaSlice<u8>,
    emitted: CudaSlice<u8>,
    dom: CudaSlice<i32>,
    winner: CudaSlice<i32>,
    depth: CudaSlice<i32>,
    hdc: CudaSlice<f32>,
    // Compartido.
    basis: CudaSlice<f32>,
    proj_r: CudaSlice<f32>,
    nodes: CudaSlice<f32>,
    node_norm: CudaSlice<f32>,
    norm_part: CudaSlice<f32>,
    tension: CudaSlice<f32>,
    node_count: CudaSlice<i32>,
    node_list: CudaSlice<i32>,
    base_lambda: CudaSlice<f64>,
    turb_sin: CudaSlice<f64>,
    byte_sin: CudaSlice<f32>,
}

fn ptr<T>(s: &CudaSlice<T>, stream: &CudaStream) -> u64 {
    let (p, _guard) = s.device_ptr(stream);
    p as u64
}

fn zeros<T: DeviceRepr + ValidAsZeroBits>(stream: &Arc<CudaStream>, n: usize) -> Result<CudaSlice<T>> {
    Ok(stream.alloc_zeros::<T>(n)?)
}

impl GpuDense {
    /// Prepara B flujos a partir de una memoria (copiada en cada flujo) y un motor caótico por
    /// flujo. `tf32` activa los tensor cores en las dos GEMM.
    pub fn new(memory: &HdcMemory, chaos: &[ChaosEngine], tf32: bool) -> Result<Self> {
        let b = chaos.len();
        let cuda = CudaContext::new(0).context("no hay GPU CUDA disponible")?;
        let stream = cuda.default_stream();
        // Sin FMA: el sub-mapa logistico es caotico, y una multiplicacion-suma fusionada redondea
        // distinto que la CPU; tras 256 iteraciones el valor ya es otro (medido: cambiaba la cadena
        // dominante en el paso 3 del test de equivalencia).
        let opts = CompileOptions { arch: Some("sm_86"), fmad: Some(false), ..Default::default() };
        let ptx = compile_ptx_with_opts(KERNELS, opts).context("NVRTC no pudo compilar los kernels")?;
        let module = cuda.load_module(ptx)?;
        let load = |n: &str| module.load_function(n).with_context(|| format!("kernel {n}"));
        let f = Funcs {
            prep: load("k_prep")?,
            submap: load("k_submap")?,
            chains: load("k_chains")?,
            collapse: load("k_collapse")?,
            read: load("k_read")?,
            winner: load("k_winner")?,
            group: load("k_group")?,
            nodes: load("k_nodes")?,
            norms: load("k_norms")?,
            post: load("k_post")?,
            plastic: load("k_plastic")?,
        };
        let blas = CudaBlas::new(stream.clone())?;
        if tf32 {
            unsafe {
                cublasSetMathMode(*blas.handle(), cublasMath_t::CUBLAS_TF32_TENSOR_OP_MATH);
            }
        }

        // Estado por flujo, replicado.
        let rep = |v: &[f32]| -> Vec<f32> { (0..b).flat_map(|_| v.iter().copied()).collect() };
        let ctx = stream.clone_htod(&rep(&memory.active_context.data))?;
        let ngram_a = stream.clone_htod(&rep(&memory.ngram_trace.data))?;
        let ngram_b = zeros::<f32>(&stream, b * D)?;
        let inertial = stream.clone_htod(&rep(&memory.global_inertial_field.data))?;
        let cmean = stream.clone_htod(&rep(&memory.context_mean.data))?;
        let mut phase_in = vec![0.0f32; D];
        for d in 0..D {
            phase_in[(d & 7) * PROJ_DIM + (d >> 3)] =
                0.70 * memory.active_context.data[d] + 0.30 * memory.global_inertial_field.data[d];
        }
        let phasebuf = stream.clone_htod(&rep(&phase_in))?;
        let mut chain_h = Vec::with_capacity(b * K * D);
        let mut driver_h = Vec::with_capacity(b * K);
        let mut phase_h = Vec::with_capacity(b * K);
        let mut sc_h = vec![0.0f32; b * 16];
        let mut coupling_h = Vec::with_capacity(b);
        for (s, eng) in chaos.iter().enumerate() {
            for ch in eng.chains.iter() {
                chain_h.extend_from_slice(&ch.state_hv.data);
                driver_h.push(ch.chaotic_driver);
                phase_h.push(ch.phase_angle);
            }
            sc_h[s * 16 + SC_TURB] = eng.turbulence_level.load();
            coupling_h.push(eng.sync_coupling.load());
        }
        let chain = stream.clone_htod(&chain_h)?;
        let driver = stream.clone_htod(&driver_h)?;
        let phase = stream.clone_htod(&phase_h)?;
        let sc = stream.clone_htod(&sc_h)?;
        let coupling = stream.clone_htod(&coupling_h)?;
        let emp = stream.clone_htod(&rep(&memory.empirical_byte_dist))?;
        let prev = stream.clone_htod(&vec![memory.prev_byte; b])?;

        // Compartido.
        let basis_h: Vec<f32> = memory.byte_basis.iter().flat_map(|h| h.data.iter().copied()).collect();
        let mut proj_h = vec![0.0f32; 8 * PROJ_DIM * 32];
        for byte in 0..V {
            let (r, j) = (byte & 7, byte >> 3);
            for k in 0..PROJ_DIM {
                proj_h[(r * PROJ_DIM + k) * 32 + j] = memory.write_projection[byte * PROJ_DIM + k];
            }
        }
        let nodes_h: Vec<f32> = memory.concept_nodes.iter().flat_map(|h| h.data.iter().copied()).collect();
        let byte_sin_h: Vec<f32> = (0..V).map(|b| ((b as f32) * 0.049087385).sin()).collect();

        let mut g = GpuDense {
            b,
            parity: [0, 0],
            st: StreamsPtrs::default(),
            sh: SharedPtrs::default(),
            ctx,
            ngram_a,
            ngram_b,
            inertial,
            cmean,
            centered: zeros(&stream, b * D)?,
            prestate: zeros(&stream, b * D)?,
            phasebuf,
            chain,
            driver,
            phase,
            lambda: zeros(&stream, b * K)?,
            cpar: zeros(&stream, b * K * 8)?,
            sub_u: zeros(&stream, b * K * V)?,
            wave: zeros(&stream, b * K * V)?,
            cand: zeros(&stream, b * K)?,
            pot: zeros(&stream, b * V)?,
            emp,
            sims: zeros(&stream, b * NC)?,
            mean_phase: zeros(&stream, b)?,
            coupling,
            sc,
            prev,
            target: zeros(&stream, b)?,
            emitted: zeros(&stream, b)?,
            dom: zeros(&stream, b)?,
            winner: zeros(&stream, b)?,
            depth: zeros(&stream, b * 3)?,
            hdc: zeros(&stream, b * V)?,
            basis: stream.clone_htod(&basis_h)?,
            proj_r: stream.clone_htod(&proj_h)?,
            nodes: stream.clone_htod(&nodes_h)?,
            node_norm: stream.clone_htod(&memory.concept_norms)?,
            norm_part: zeros(&stream, NC * NODE_CHUNKS)?,
            tension: stream.clone_htod(&memory.concept_tension)?,
            node_count: zeros(&stream, NC * 2)?,
            node_list: zeros(&stream, b.max(1))?,
            base_lambda: stream.clone_htod(&BASE_STRETCH_FACTORS)?,
            turb_sin: stream.clone_htod(&(0..K).map(|k| ((k as f64 + 1.0) * 0.73).sin().abs()).collect::<Vec<f64>>())?,
            byte_sin: stream.clone_htod(&byte_sin_h)?,
            stream,
            blas,
            f,
        };
        g.refresh_ptrs();
        Ok(g)
    }

    fn refresh_ptrs(&mut self) {
        let s = &self.stream;
        self.st = StreamsPtrs {
            ctx: ptr(&self.ctx, s),
            ngram_a: ptr(&self.ngram_a, s),
            ngram_b: ptr(&self.ngram_b, s),
            inertial: ptr(&self.inertial, s),
            cmean: ptr(&self.cmean, s),
            centered: ptr(&self.centered, s),
            prestate: ptr(&self.prestate, s),
            phasebuf: ptr(&self.phasebuf, s),
            chain: ptr(&self.chain, s),
            driver: ptr(&self.driver, s),
            phase: ptr(&self.phase, s),
            lambda: ptr(&self.lambda, s),
            cpar: ptr(&self.cpar, s),
            sub_u: ptr(&self.sub_u, s),
            wave: ptr(&self.wave, s),
            cand: ptr(&self.cand, s),
            pot: ptr(&self.pot, s),
            emp: ptr(&self.emp, s),
            sims: ptr(&self.sims, s),
            mean_phase: ptr(&self.mean_phase, s),
            coupling: ptr(&self.coupling, s),
            sc: ptr(&self.sc, s),
            prev: ptr(&self.prev, s),
            target: ptr(&self.target, s),
            emitted: ptr(&self.emitted, s),
            dom: ptr(&self.dom, s),
            winner: ptr(&self.winner, s),
            depth: ptr(&self.depth, s),
        };
        self.sh = SharedPtrs {
            basis: ptr(&self.basis, s),
            proj_r: ptr(&self.proj_r, s),
            nodes: ptr(&self.nodes, s),
            node_norm: ptr(&self.node_norm, s),
            norm_part: ptr(&self.norm_part, s),
            tension: ptr(&self.tension, s),
            node_count: ptr(&self.node_count, s),
            node_list: ptr(&self.node_list, s),
        };
    }

    /// Lectura de la proyección (componente `hdc`) de cada flujo para el paso que empieza:
    /// `out[s * 256 + b]`, igual que `component_scores().c[0]`.
    pub fn hdc_readout(&mut self) -> Result<Vec<f32>> {
        self.readout_range(0, self.b)
    }

    /// Como [`Self::hdc_readout`], solo para los flujos `lo..lo + n`.
    pub fn readout_range(&mut self, lo: usize, n: usize) -> Result<Vec<f32>> {
        self.launch_projection_range(lo, n)?;
        let raw = self.stream.clone_dtoh(&self.hdc.slice(lo * V..(lo + n) * V))?;
        let mut out = vec![0.0f32; n * V];
        for s in 0..n {
            for byte in 0..V {
                out[s * V + byte] = raw[s * V + (byte & 7) * 32 + (byte >> 3)] / 32.0;
            }
        }
        Ok(out)
    }

    /// Solo lanza la GEMM de la lectura (sin descargar), para medir.
    pub fn launch_projection(&mut self) -> Result<()> {
        self.launch_projection_range(0, self.b)
    }

    fn launch_projection_range(&mut self, lo: usize, n: usize) -> Result<()> {
        let cfg = GemmConfig {
            transa: cublasOperation_t::CUBLAS_OP_N,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: 32,
            n: n as i32,
            k: PROJ_DIM as i32,
            alpha: 1.0f32,
            lda: 32,
            ldb: D as i32,
            beta: 0.0f32,
            ldc: V as i32,
        };
        let batched = StridedBatchedConfig {
            gemm: cfg,
            batch_size: 8,
            stride_a: (PROJ_DIM * 32) as i64,
            stride_b: PROJ_DIM as i64,
            stride_c: 32,
        };
        let phase = self.phasebuf.slice(lo * D..(lo + n) * D);
        let mut out = self.hdc.slice_mut(lo * V..(lo + n) * V);
        unsafe { self.blas.gemm_strided_batched(batched, &self.proj_r, &phase, &mut out)? };
        Ok(())
    }

    /// Un paso del ciclo para los B flujos: `pot` = potencias mezcladas (B x 256, de la CPU),
    /// `target` = byte real de cada flujo, `depth` = profundidad de `{` `(` `[` antes de leerlo.
    pub fn step(&mut self, pot: &[f32], target: &[u8], depth: &[i32]) -> Result<()> {
        self.stream.memcpy_htod(pot, &mut self.pot)?;
        self.upload_step_inputs(target, depth)?;
        self.launch_step()
    }

    /// Un paso para los flujos `lo..lo + n` (rango `id`: 0 o 1). Devuelve sus bytes emitidos y
    /// sus escalares (16 por flujo). Bloquea hasta que la GPU termina.
    pub fn step_range(
        &mut self,
        id: usize,
        lo: usize,
        n: usize,
        pot: &[f32],
        target: &[u8],
        depth: &[i32],
    ) -> Result<(Vec<u8>, Vec<f32>)> {
        self.stream.memcpy_htod(pot, &mut self.pot.slice_mut(lo * V..(lo + n) * V))?;
        self.stream.memcpy_htod(target, &mut self.target.slice_mut(lo..lo + n))?;
        self.stream.memcpy_htod(depth, &mut self.depth.slice_mut(lo * 3..(lo + n) * 3))?;
        self.launch_step_range(id, lo, n)?;
        let emitted = self.stream.clone_dtoh(&self.emitted.slice(lo..lo + n))?;
        let sc = self.stream.clone_dtoh(&self.sc.slice(lo * 16..(lo + n) * 16))?;
        Ok((emitted, sc))
    }

    /// Punteros de los datos por flujo desplazados al flujo `lo`.
    fn ptrs_at(&self, lo: usize) -> StreamsPtrs {
        let f = |p: u64, per_stream_bytes: usize| p + (lo * per_stream_bytes) as u64;
        let st = self.st;
        let (f4, f8) = (4usize, 8usize);
        StreamsPtrs {
            ctx: f(st.ctx, D * f4),
            ngram_a: f(st.ngram_a, D * f4),
            ngram_b: f(st.ngram_b, D * f4),
            inertial: f(st.inertial, D * f4),
            cmean: f(st.cmean, D * f4),
            centered: f(st.centered, D * f4),
            prestate: f(st.prestate, D * f4),
            phasebuf: f(st.phasebuf, D * f4),
            chain: f(st.chain, K * D * f4),
            driver: f(st.driver, K * f8),
            phase: f(st.phase, K * f8),
            lambda: f(st.lambda, K * f8),
            cpar: f(st.cpar, K * 8 * f4),
            sub_u: f(st.sub_u, K * V * f4),
            wave: f(st.wave, K * V * f4),
            cand: f(st.cand, K * f4),
            pot: f(st.pot, V * f4),
            emp: f(st.emp, V * f4),
            sims: f(st.sims, NC * f4),
            mean_phase: f(st.mean_phase, f8),
            coupling: f(st.coupling, f8),
            sc: f(st.sc, 16 * f4),
            prev: f(st.prev, 1),
            target: f(st.target, 1),
            emitted: f(st.emitted, 1),
            dom: f(st.dom, f4),
            winner: f(st.winner, f4),
            depth: f(st.depth, 3 * f4),
        }
    }

    /// Sube el byte real y las profundidades (separado para medir solo la GPU).
    pub fn upload_step_inputs(&mut self, target: &[u8], depth: &[i32]) -> Result<()> {
        self.stream.memcpy_htod(target, &mut self.target)?;
        self.stream.memcpy_htod(depth, &mut self.depth)?;
        Ok(())
    }

    /// Usa como potencias la propia lectura `hdc` (para medir la GPU sin la CPU).
    pub fn use_hdc_as_potentials(&mut self) -> Result<()> {
        self.stream.memcpy_dtod(&self.hdc, &mut self.pot)?;
        Ok(())
    }

    /// Lanza todos los kernels del paso.
    pub fn launch_step(&mut self) -> Result<()> {
        self.launch_step_range(0, 0, self.b)
    }

    fn launch_step_range(&mut self, id: usize, lo: usize, n: usize) -> Result<()> {
        let b = n as i32;
        let bu = n as u32;
        let s = self.stream.clone();
        let st = self.ptrs_at(lo);
        let sh = self.sh;
        let parity = self.parity[id];
        let per_stream = |threads: u32| LaunchConfig { grid_dim: (bu, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
        let over = |n: u32, threads: u32| LaunchConfig {
            grid_dim: (n.div_ceil(threads), 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            s.launch_builder(&self.f.prep).arg(&st).arg(&b).launch(over(bu, 128))?;
            s.launch_builder(&self.f.submap).arg(&st).arg(&b).arg(&self.base_lambda).arg(&self.turb_sin).launch(over(bu * K as u32, 128))?;
            s.launch_builder(&self.f.chains)
                .arg(&st)
                .arg(&self.byte_sin)
                .launch(LaunchConfig { grid_dim: (bu * K as u32, 1, 1), block_dim: (512, 1, 1), shared_mem_bytes: 0 })?;
            s.launch_builder(&self.f.collapse).arg(&st).launch(per_stream(256))?;
            s.launch_builder(&self.f.read).arg(&st).arg(&sh).arg(&parity).launch(per_stream(512))?;
        }
        // sims^T (64 x B) = nodos (op T) x centrados (D x B)
        let cfg = GemmConfig {
            transa: cublasOperation_t::CUBLAS_OP_T,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: NC as i32,
            n: b,
            k: D as i32,
            alpha: 1.0f32,
            lda: D as i32,
            ldb: D as i32,
            beta: 0.0f32,
            ldc: NC as i32,
        };
        let centered = self.centered.slice(lo * D..(lo + n) * D);
        let mut sims = self.sims.slice_mut(lo * NC..(lo + n) * NC);
        unsafe { self.blas.gemm(cfg, &self.nodes, &centered, &mut sims)? };
        unsafe {
            s.launch_builder(&self.f.winner).arg(&st).arg(&sh).arg(&b).launch(over(bu, 128))?;
            s.launch_builder(&self.f.group)
                .arg(&st)
                .arg(&sh)
                .arg(&b)
                .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (NC as u32, 1, 1), shared_mem_bytes: 0 })?;
            s.launch_builder(&self.f.nodes).arg(&st).arg(&sh).launch(LaunchConfig {
                grid_dim: (NC as u32, NODE_CHUNKS as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
            s.launch_builder(&self.f.norms)
                .arg(&sh)
                .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (NC as u32, 1, 1), shared_mem_bytes: 0 })?;
            s.launch_builder(&self.f.post).arg(&st).arg(&sh).launch(per_stream(512))?;
            s.launch_builder(&self.f.plastic).arg(&st).arg(&sh).launch(per_stream(256))?;
        }
        self.parity[id] ^= 1;
        Ok(())
    }

    pub fn synchronize(&self) -> Result<()> {
        self.stream.synchronize()?;
        Ok(())
    }

    /// Bytes emitidos por el colapso en el último paso.
    pub fn emitted(&self) -> Result<Vec<u8>> {
        Ok(self.stream.clone_dtoh(&self.emitted)?)
    }

    /// Escalares de cada flujo (16 por flujo; ver `SC_*`).
    pub fn scalars(&self) -> Result<Vec<f32>> {
        Ok(self.stream.clone_dtoh(&self.sc)?)
    }

    /// Ganador de cada flujo en el último paso.
    pub fn winners(&self) -> Result<Vec<i32>> {
        Ok(self.stream.clone_dtoh(&self.winner)?)
    }

    /// Cadena dominante de cada flujo y ondas de las 10 cadenas (B x 10 x 256), pruebas.
    pub fn dominant_and_waves(&self) -> Result<(Vec<i32>, Vec<f32>)> {
        Ok((self.stream.clone_dtoh(&self.dom)?, self.stream.clone_dtoh(&self.wave)?))
    }

    /// Estado de todos los flujos (B x 8192 cada vector; cadenas B x 10 x 8192; frecuencias B x 256).
    pub fn download_streams(&self) -> Result<AllStreams> {
        let ngram = if self.parity[0] == 1 { &self.ngram_b } else { &self.ngram_a };
        Ok(AllStreams {
            ctx: self.stream.clone_dtoh(&self.ctx)?,
            ngram: self.stream.clone_dtoh(ngram)?,
            inertial: self.stream.clone_dtoh(&self.inertial)?,
            cmean: self.stream.clone_dtoh(&self.cmean)?,
            emp: self.stream.clone_dtoh(&self.emp)?,
            chains: self.stream.clone_dtoh(&self.chain)?,
        })
    }

    pub fn snapshot(&self, s: usize) -> Result<StreamSnapshot> {
        let cut = |v: Vec<f32>, n: usize| v[s * n..(s + 1) * n].to_vec();
        let ngram = if self.parity[0] == 1 { &self.ngram_b } else { &self.ngram_a };
        Ok(StreamSnapshot {
            ctx: cut(self.stream.clone_dtoh(&self.ctx)?, D),
            ngram: cut(self.stream.clone_dtoh(ngram)?, D),
            inertial: cut(self.stream.clone_dtoh(&self.inertial)?, D),
            cmean: cut(self.stream.clone_dtoh(&self.cmean)?, D),
            chains: cut(self.stream.clone_dtoh(&self.chain)?, K * D),
            driver: self.stream.clone_dtoh(&self.driver)?[s * K..(s + 1) * K].to_vec(),
            phase: self.stream.clone_dtoh(&self.phase)?[s * K..(s + 1) * K].to_vec(),
            emp: cut(self.stream.clone_dtoh(&self.emp)?, V),
            sc: cut(self.stream.clone_dtoh(&self.sc)?, 16),
            coupling: self.stream.clone_dtoh(&self.coupling)?[s],
        })
    }

    /// Nodos, normas, tensión y proyección (en el orden de `HdcMemory::write_projection`).
    pub fn shared_snapshot(&self) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        let proj_r = self.stream.clone_dtoh(&self.proj_r)?;
        let mut proj = vec![0.0f32; V * PROJ_DIM];
        for byte in 0..V {
            let (r, j) = (byte & 7, byte >> 3);
            for k in 0..PROJ_DIM {
                proj[byte * PROJ_DIM + k] = proj_r[(r * PROJ_DIM + k) * 32 + j];
            }
        }
        Ok((
            self.stream.clone_dtoh(&self.nodes)?,
            self.stream.clone_dtoh(&self.node_norm)?,
            self.stream.clone_dtoh(&self.tension)?,
            proj,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trainer::{LogosTrainer, TrainerConfig};
    use candle_core::Device;

    fn copy_engine(e: &ChaosEngine) -> ChaosEngine {
        let mut c = ChaosEngine::with_seed(0);
        c.chains = e.chains.clone();
        c.turbulence_level.store(e.turbulence_level.load());
        c.sync_coupling.store(e.sync_coupling.load());
        c
    }

    fn max_rel(a: &[f32], b: &[f32]) -> f32 {
        let scale = a.iter().map(|x| x.abs()).fold(1e-6f32, f32::max);
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max) / scale
    }

    /// Un paso en la GPU con B = 1 da el mismo estado que `step_mirror_cycle` en la CPU.
    #[test]
    fn one_step_matches_the_cpu() -> Result<()> {
        let memory = HdcMemory::with_table_divisor(Device::Cpu, 1024)?;
        let mut t = LogosTrainer::new(TrainerConfig::default(), memory, ChaosEngine::with_seed(7));
        let text = b"P: Que es la fotosintesis? R: Es el proceso por el cual las plantas producen energia.\x03Once upon a time there was a cat.\x03";
        for &x in text.iter().cycle().take(600) {
            t.step_mirror_cycle(x);
        }
        let mut gpu = GpuDense::new(&t.memory, &[copy_engine(&t.chaos)], false)?;
        for (step, &x) in text.iter().take(12).enumerate() {
            let scores = t.memory.component_scores(&t.memory.active_context, &t.memory.global_inertial_field, &t.memory.history);
            let pot = HdcMemory::mix_components(&scores, &t.memory.active_mix(&scores));
            let hdc = gpu.hdc_readout()?;
            let err = max_rel(&scores.c[0], &hdc);
            assert!(err < 5e-4, "paso {step}: lectura hdc difiere {err}");
            let depth = [t.memory.brace_depth, t.memory.paren_depth, t.memory.bracket_depth];
            // La GPU recibe las potencias de la CPU, como en el entrenamiento híbrido.
            gpu.step(&pot, &[x], &depth)?;
            let (cpu_emitted, _) = t.step_mirror_cycle(x);
            gpu.synchronize()?;
            assert_eq!(gpu.emitted()?[0], cpu_emitted, "paso {step}: byte emitido");
            let snap = gpu.snapshot(0)?;
            let m = &t.memory;
            let (dom, wave) = gpu.dominant_and_waves()?;
            let best = cpu_emitted as usize;
            let cpu_dom = (0..K).fold(0, |d, k| {
                if t.chaos.chains[k].byte_wave[best] > t.chaos.chains[d].byte_wave[best] { k } else { d }
            });
            assert_eq!(dom[0] as usize, cpu_dom, "paso {step}: cadena dominante");
            let cpu_wave: Vec<f32> = t.chaos.chains.iter().flat_map(|c| c.byte_wave.iter().copied()).collect();
            assert!(max_rel(&wave, &cpu_wave) < 1e-5, "paso {step}: ondas");
            for (name, g, c) in [
                ("contexto", &snap.ctx, &m.active_context.data[..]),
                ("ngram", &snap.ngram, &m.ngram_trace.data[..]),
                ("inercial", &snap.inertial, &m.global_inertial_field.data[..]),
                ("media", &snap.cmean, &m.context_mean.data[..]),
                ("emp", &snap.emp, &m.empirical_byte_dist[..]),
            ] {
                let e = max_rel(g, c);
                assert!(e < 1e-5, "paso {step}: {name} difiere {e}");
            }
            for k in 0..K {
                let e = max_rel(&snap.chains[k * D..(k + 1) * D], &t.chaos.chains[k].state_hv.data);
                assert!(e < 1e-5, "paso {step}: cadena {k} difiere {e}");
                assert!((snap.driver[k] - t.chaos.chains[k].chaotic_driver).abs() < 1e-12, "paso {step}: driver {k}");
                assert!((snap.phase[k] - t.chaos.chains[k].phase_angle).abs() < 1e-12, "paso {step}: fase {k}");
            }
            assert!((snap.sc[SC_TURB] - t.chaos.turbulence_level.load()).abs() < 1e-6, "paso {step}: turbulencia");
            assert!((snap.coupling - t.chaos.sync_coupling.load()).abs() < 1e-9, "paso {step}: acoplamiento");
            let (nodes, norms, tension, proj) = gpu.shared_snapshot()?;
            let w = gpu.winners()?[0] as usize;
            assert_eq!(w, m.last_concept, "paso {step}: nodo ganador");
            assert!(max_rel(&nodes[w * D..(w + 1) * D], &m.concept_nodes[w].data) < 1e-5, "paso {step}: nodo");
            assert!(max_rel(&norms, &m.concept_norms) < 1e-5, "paso {step}: normas");
            assert!(max_rel(&tension, &m.concept_tension) < 1e-6, "paso {step}: tensión");
            assert!(max_rel(&proj, &m.write_projection) < 1e-5, "paso {step}: proyección");
        }
        Ok(())
    }
}
