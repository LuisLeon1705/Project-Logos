//! Entrenamiento híbrido CPU + GPU (feature `gpu`).
//!
//! B flujos avanzan sincronizados, un byte por paso:
//! 1. GPU: lectura de la proyección (componente `hdc`) de los B flujos.
//! 2. CPU (todos los hilos): para cada flujo, tablas de contexto, puentes y modelo de palabras,
//!    mezcla y actualización de la mezcla; se suben las potencias.
//! 3. GPU: cadenas caóticas, colapso, No-Drop, lectura con los 64 nodos, fuerzas vitales y
//!    plasticidad de la proyección; se bajan el byte emitido, la ganancia y la fricción.
//! 4. CPU: estado de texto de cada flujo y plasticidad de las tablas (listas de cambios).
//!
//! Cada `merge_every` pasos se aplican las listas de cambios de las tablas (en orden de flujo) y
//! se funde la mezcla, igual que `--hilos B --ronda-bytes merge_every` en la CPU, que se midió:
//! 256 flujos x 64 bytes, 1.569 BPB y 50-60 % de respuestas que terminan solas a 20 MB.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::Result;
use rayon::prelude::*;

use crate::chaos_engine::ChaosEngine;
use crate::context_tables::{ContextTables, TableLog};
use crate::gpu::{GpuDense, SC_FRICTION, SC_GAIN};
use crate::hdc_memory::{BYTE_VOCAB, HDC_DIM, HdcMemory};
use crate::trainer::{LogosTrainer, MixCursor, TrainLimits, WeightedSource, next_mixed_sample};

const V: usize = BYTE_VOCAB;

/// Antes del paso de la GPU: componentes de la CPU con la lectura HDC de la GPU, mezcla,
/// actualización de la mezcla con el byte real, y profundidad de `{` `(` `[` de cada flujo.
fn pre_half(ms: &mut [HdcMemory], hdc: &[f32], targets: &[u8], pot: &mut [f32], depth: &mut [i32]) {
    ms.par_iter_mut()
        .zip(pot.par_chunks_mut(V))
        .zip(depth.par_chunks_mut(3))
        .enumerate()
        .for_each(|(k, ((m, p), d))| {
            let h: &[f32; V] = hdc[k * V..(k + 1) * V].try_into().expect("256 valores");
            let scores = m.component_scores_with_hdc(h);
            let pots = HdcMemory::mix_components(&scores, &m.active_mix(&scores));
            m.update_mixer(&scores, &pots, targets[k]);
            p.copy_from_slice(&pots);
            d.copy_from_slice(&[m.brace_depth, m.paren_depth, m.bracket_depth]);
        });
}

/// Después del paso de la GPU: estado de texto y plasticidad de las tablas de cada flujo.
fn post_half(ms: &mut [HdcMemory], targets: &[u8], emitted: &[u8], sc: &[f32]) {
    ms.par_iter_mut().enumerate().for_each(|(k, m)| {
        let pre = m.history;
        let x = targets[k];
        m.read_byte_text(x);
        m.apply_table_plasticity(&pre, x, emitted[k], sc[k * 16 + SC_GAIN], sc[k * 16 + SC_FRICTION]);
    });
}

impl LogosTrainer {
    /// Entrenamiento híbrido con `streams` flujos sincronizados en la GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn train_hybrid(
        &mut self,
        sources: &mut [WeightedSource],
        limits: TrainLimits,
        stop: Arc<AtomicBool>,
        streams: usize,
        merge_every: usize,
        seed: u64,
        tf32: bool,
        overlap: bool,
    ) -> Result<()> {
        let b = streams.max(1);
        let overlap = overlap && b >= 2;
        let merge_every = merge_every.max(1);
        self.memory.learning_enabled = true;

        // Estado de texto y aprendizaje de la CPU de cada flujo; las tablas se comparten.
        let mut mems: Vec<HdcMemory> = (0..b)
            .map(|_| {
                let mut m = self.memory.clone();
                m.table_log = Some(TableLog::default());
                m.word_df_log = Some(Vec::new());
                m
            })
            .collect();
        let chaos: Vec<ChaosEngine> = (0..b).map(|k| ChaosEngine::with_seed(seed as u128 + k as u128)).collect();
        let mut gpu = GpuDense::new(&self.memory, &chaos, tf32)?;
        drop(chaos);
        let placeholder = Arc::new(ContextTables::new(1 << 16));

        println!("==========================================================================================");
        println!(
            "  PROJECT-LOGOS :: ENTRENAMIENTO HÍBRIDO CPU + GPU ({} flujos sincronizados, fusión cada {} pasos{}{})",
            b,
            merge_every,
            if tf32 { ", GEMM en TF32" } else { "" },
            if overlap { ", CPU y GPU solapadas en dos mitades" } else { "" }
        );
        println!("  Cerebro: '{}' | Ctrl+C guarda y sale", self.config.checkpoint_path.display());
        for ws in sources.iter() {
            println!("  · {:<20} peso {} | reanuda en la muestra {}", ws.source.name, ws.weight, ws.source.consumed);
        }
        println!("==========================================================================================");

        let start = Instant::now();
        let mut last_save = Instant::now();
        let mut session_bytes: u64 = 0;
        let mut next_telemetry = self.config.telemetry_interval as u64;
        let mut cursor = MixCursor::new(sources);
        let mut carry: Vec<Vec<u8>> = vec![Vec::new(); b];
        let mut pot = vec![0.0f32; b * V];
        let mut depth = vec![0i32; b * 3];
        let mut targets = vec![0u8; b];
        let mut absorbed: u64 = 0;
        let (mut t_gpu, mut t_cpu, mut t_merge) = (0.0f64, 0.0f64, 0.0f64);
        // Con solapamiento: lectura HDC de cada mitad para su próximo paso.
        let (mut hdc_a, mut hdc_b): (Vec<f32>, Vec<f32>) = (Vec::new(), Vec::new());

        loop {
            if stop.load(Ordering::Relaxed) {
                println!("\n[Ctrl+C] Deteniendo y guardando...");
                break;
            }
            if limits.max_duration.is_some_and(|d| start.elapsed() >= d) {
                break;
            }
            let per_stream = match limits.max_bytes {
                Some(m) if session_bytes >= m => break,
                Some(m) => (((m - session_bytes) as usize).div_ceil(b)).min(merge_every),
                None => merge_every,
            };

            // Bytes de esta ronda para cada flujo; cada flujo sigue su muestra en la siguiente.
            let mut handed_out = session_bytes;
            for c in carry.iter_mut() {
                while c.len() < per_stream {
                    let progress = limits.progress(handed_out, start.elapsed());
                    let Some(sample) = next_mixed_sample(sources, &mut cursor, progress)? else { break };
                    handed_out += sample.len() as u64;
                    c.extend_from_slice(sample.as_bytes());
                }
            }
            let steps = carry.iter().map(|c| c.len().min(per_stream)).min().unwrap_or(0);
            if steps == 0 {
                println!("\n[Datos] Todos los datasets dieron sus vueltas permitidas (max_vueltas).");
                break;
            }

            if overlap {
                // Dos mitades A y B: mientras la GPU calcula el paso de una, la CPU termina el
                // paso anterior de la otra y prepara el siguiente. Lo compartido de la GPU
                // (proyección, nodos, tensión) se actualiza mitad tras mitad, en orden de flujo.
                let h = b / 2;
                let tg = |t: usize, lo: usize, hi: usize| -> Vec<u8> { carry[lo..hi].iter().map(|c| c[t]).collect() };
                if hdc_a.is_empty() {
                    hdc_a = gpu.readout_range(0, h)?;
                    hdc_b = gpu.readout_range(h, b - h)?;
                }
                let (pot_a, pot_b) = pot.split_at_mut(h * V);
                let (dep_a, dep_b) = depth.split_at_mut(h * 3);
                let (ma, mb) = mems.split_at_mut(h);
                let c0 = Instant::now();
                pre_half(ma, &hdc_a, &tg(0, 0, h), pot_a, dep_a);
                pre_half(mb, &hdc_b, &tg(0, h, b), pot_b, dep_b);
                t_cpu += c0.elapsed().as_secs_f64();
                let mut prev_b: Option<(Vec<u8>, Vec<f32>, Vec<u8>)> = None;
                for t in 0..steps {
                    let tg_a = tg(t, 0, h);
                    let tg_b = tg(t, h, b);
                    let p0 = Instant::now();
                    // Fase 1: GPU con A; CPU termina B(t-1) y prepara B(t).
                    let (res_a, cpu1) = std::thread::scope(|s| {
                        let g = &mut gpu;
                        let (pa, da, ta) = (&*pot_a, &*dep_a, &tg_a);
                        let job = s.spawn(move || -> Result<(Vec<u8>, Vec<f32>, Vec<f32>)> {
                            let (e, sc) = g.step_range(0, 0, h, pa, ta, da)?;
                            Ok((e, sc, g.readout_range(0, h)?))
                        });
                        let c = Instant::now();
                        if let Some((e, sc, tgp)) = prev_b.take() {
                            post_half(mb, &tgp, &e, &sc);
                            pre_half(mb, &hdc_b, &tg_b, pot_b, dep_b);
                        }
                        let cpu = c.elapsed().as_secs_f64();
                        (job.join().expect("el hilo de la GPU falló"), cpu)
                    });
                    let (em_a, sc_a, hd_a) = res_a?;
                    hdc_a = hd_a;
                    // Fase 2: GPU con B; CPU termina A(t) y prepara A(t+1).
                    let (res_b, cpu2) = std::thread::scope(|s| {
                        let g = &mut gpu;
                        let (pb, db, tb) = (&*pot_b, &*dep_b, &tg_b);
                        let job = s.spawn(move || -> Result<(Vec<u8>, Vec<f32>, Vec<f32>)> {
                            let (e, sc) = g.step_range(1, h, b - h, pb, tb, db)?;
                            Ok((e, sc, g.readout_range(h, b - h)?))
                        });
                        let c = Instant::now();
                        post_half(ma, &tg_a, &em_a, &sc_a);
                        if t + 1 < steps {
                            pre_half(ma, &hdc_a, &tg(t + 1, 0, h), pot_a, dep_a);
                        }
                        let cpu = c.elapsed().as_secs_f64();
                        (job.join().expect("el hilo de la GPU falló"), cpu)
                    });
                    let (em_b, sc_b, hd_b) = res_b?;
                    hdc_b = hd_b;
                    t_gpu += p0.elapsed().as_secs_f64();
                    t_cpu += cpu1 + cpu2;
                    let hits = em_a.iter().zip(&tg_a).filter(|(e, x)| e == x).count()
                        + em_b.iter().zip(&tg_b).filter(|(e, x)| e == x).count();
                    absorbed += (10 * b + (b - hits)) as u64;
                    self.ema_accuracy = 0.99 * self.ema_accuracy + 0.01 * hits as f32 / b as f32;
                    let fr: f32 = (0..h).map(|k| sc_a[k * 16 + SC_FRICTION]).sum::<f32>()
                        + (0..b - h).map(|k| sc_b[k * 16 + SC_FRICTION]).sum::<f32>();
                    self.ema_friction = 0.98 * self.ema_friction + 0.02 * fr / b as f32;
                    prev_b = Some((em_b, sc_b, tg_b));
                }
                if let Some((e, sc, tgp)) = prev_b.take() {
                    let c = Instant::now();
                    post_half(mb, &tgp, &e, &sc);
                    t_cpu += c.elapsed().as_secs_f64();
                }
            } else {
            for step in 0..steps {
                for (t, c) in targets.iter_mut().zip(carry.iter()) {
                    *t = c[step];
                }
                let t0 = Instant::now();
                let hdc = gpu.hdc_readout()?;
                let t1 = Instant::now();
                mems.par_iter_mut()
                    .zip(pot.par_chunks_mut(V))
                    .zip(depth.par_chunks_mut(3))
                    .enumerate()
                    .for_each(|(k, ((m, p), d))| {
                        let h: &[f32; V] = hdc[k * V..(k + 1) * V].try_into().expect("256 valores");
                        let scores = m.component_scores_with_hdc(h);
                        let pots = HdcMemory::mix_components(&scores, &m.active_mix(&scores));
                        m.update_mixer(&scores, &pots, targets[k]);
                        p.copy_from_slice(&pots);
                        d.copy_from_slice(&[m.brace_depth, m.paren_depth, m.bracket_depth]);
                    });
                let t2 = Instant::now();
                gpu.step(&pot, &targets, &depth)?;
                let emitted = gpu.emitted()?;
                let sc = gpu.scalars()?;
                let t3 = Instant::now();
                mems.par_iter_mut().enumerate().for_each(|(k, m)| {
                    let pre = m.history;
                    let x = targets[k];
                    m.read_byte_text(x);
                    m.apply_table_plasticity(&pre, x, emitted[k], sc[k * 16 + SC_GAIN], sc[k * 16 + SC_FRICTION]);
                });
                let t4 = Instant::now();
                t_gpu += (t1 - t0).as_secs_f64() + (t3 - t2).as_secs_f64();
                t_cpu += (t2 - t1).as_secs_f64() + (t4 - t3).as_secs_f64();
                // No-Drop en la GPU: 9 cadenas + residuo del nodo (+ el byte emitido si falló).
                let hits = emitted.iter().zip(targets.iter()).filter(|(e, t)| e == t).count();
                absorbed += (10 * b + (b - hits)) as u64;
                let acc = hits as f32 / b as f32;
                self.ema_accuracy = 0.99 * self.ema_accuracy + 0.01 * acc;
                let n = b as f32;
                self.ema_friction = 0.98 * self.ema_friction + 0.02 * (0..b).map(|k| sc[k * 16 + SC_FRICTION]).sum::<f32>() / n;
            }
            }
            for c in carry.iter_mut() {
                c.drain(..steps);
            }
            let round = (steps * b) as u64;
            session_bytes += round;

            // Fusión: listas de cambios de las tablas en orden de flujo, y la mezcla.
            let tm = Instant::now();
            {
                let mut logs: Vec<TableLog> = Vec::with_capacity(b);
                for m in mems.iter_mut() {
                    logs.push(m.table_log.take().unwrap_or_default());
                    m.tables = Arc::clone(&placeholder);
                }
                let refs: Vec<&TableLog> = logs.iter().collect();
                Arc::get_mut(&mut self.memory.tables)
                    .expect("las tablas siguen compartidas al fusionar")
                    .apply_logs(&refs);
                let mrefs: Vec<&HdcMemory> = mems.iter().collect();
                self.memory.merge_cpu_side(&mrefs, round);
                for (m, mut log) in mems.iter_mut().zip(logs) {
                    log.clear();
                    m.table_log = Some(log);
                    m.tables = Arc::clone(&self.memory.tables);
                }
            }
            let touched: Vec<u32> = mems.iter().flat_map(|m| m.word_df_log.as_deref().unwrap_or(&[]).iter().copied()).collect();
            let base = &self.memory;
            mems.par_iter_mut().for_each(|m| m.copy_cpu_side_from(base, &touched));
            t_merge += tm.elapsed().as_secs_f64();

            if session_bytes >= next_telemetry {
                next_telemetry = session_bytes + self.config.telemetry_interval as u64;
                let el = start.elapsed().as_secs_f64().max(1e-6);
                println!(
                    "\n[{:>10} bytes (total {:>11}) | {:>7.0} B/s | GPU {:.0}% CPU {:.0}% fusión {:.0}%] Acierto: {:>4.1}% | L_fric: {:.3}",
                    session_bytes,
                    self.memory.total_steps_trained,
                    session_bytes as f64 / el,
                    100.0 * t_gpu / el,
                    100.0 * t_cpu / el,
                    100.0 * t_merge / el,
                    self.ema_accuracy * 100.0,
                    self.ema_friction
                );
            }
            if last_save.elapsed() >= self.config.checkpoint_every {
                self.sync_from_gpu(&gpu, &mems, absorbed, false)?;
                absorbed = 0;
                self.save_all(sources, session_bytes, start.elapsed())?;
                last_save = Instant::now();
            }
        }

        self.sync_from_gpu(&gpu, &mems, absorbed, true)?;
        self.save_all(sources, session_bytes, start.elapsed())?;
        let el = start.elapsed().as_secs_f64().max(1e-6);
        println!("==========================================================================================");
        println!(
            "  Sesión terminada: {} bytes en {:.1} min ({:.0} B/s; GPU {:.0}%, CPU {:.0}%, fusión {:.0}%) | Total aprendido: {} bytes",
            session_bytes,
            el / 60.0,
            session_bytes as f64 / el,
            100.0 * t_gpu / el,
            100.0 * t_cpu / el,
            100.0 * t_merge / el,
            self.memory.total_steps_trained
        );
        println!("==========================================================================================");
        Ok(())
    }

    /// Trae a `self.memory` lo que aprendió la GPU (proyección, nodos, tensión) y el estado del
    /// flujo 0. Con `absorb_rest`, los demás flujos y todas las cadenas se absorben en el campo
    /// inercial (No-Drop), como hace el entrenamiento en paralelo de la CPU al terminar.
    fn sync_from_gpu(&mut self, gpu: &GpuDense, mems: &[HdcMemory], absorbed: u64, absorb_rest: bool) -> Result<()> {
        let (nodes, norms, tension, proj) = gpu.shared_snapshot()?;
        for (n, node) in self.memory.concept_nodes.iter_mut().enumerate() {
            node.data.copy_from_slice(&nodes[n * HDC_DIM..(n + 1) * HDC_DIM]);
        }
        self.memory.concept_norms.copy_from_slice(&norms);
        self.memory.concept_tension.copy_from_slice(&tension);
        self.memory.write_projection.copy_from_slice(&proj);
        self.memory.adopt_stream_state(&mems[0]);
        let all = gpu.download_streams()?;
        let d = HDC_DIM;
        self.memory.active_context.data.copy_from_slice(&all.ctx[..d]);
        self.memory.ngram_trace.data.copy_from_slice(&all.ngram[..d]);
        self.memory.global_inertial_field.data.copy_from_slice(&all.inertial[..d]);
        self.memory.context_mean.data.copy_from_slice(&all.cmean[..d]);
        self.memory.empirical_byte_dist.copy_from_slice(&all.emp[..V]);
        self.memory.absorbed_ghost_states = self.memory.absorbed_ghost_states.wrapping_add(absorbed);
        if absorb_rest {
            let mut hv = crate::hdc_memory::HyperVector::zeros();
            for s in 0..gpu.b {
                if s > 0 {
                    hv.data.copy_from_slice(&all.ctx[s * d..(s + 1) * d]);
                    self.memory.absorb_discarded_state(&hv, 0.0025);
                    hv.data.copy_from_slice(&all.ngram[s * d..(s + 1) * d]);
                    self.memory.absorb_discarded_state(&hv, 0.0025);
                }
                for k in 0..crate::chaos_engine::NUM_CHAINS {
                    let off = (s * crate::chaos_engine::NUM_CHAINS + k) * d;
                    hv.data.copy_from_slice(&all.chains[off..off + d]);
                    self.memory.absorb_discarded_state(&hv, 0.0025);
                }
            }
        }
        Ok(())
    }
}
