//! # Module: `trainer`
//! Mirror-Cycle Language & Code Acquisition Pipeline (`Read <-> Write`), Vital Dynamics Engine
//! ($\mathcal{L}_{\text{fric}}, R_{\text{cur}}, R_{\text{sync}}$), streaming curriculum over the
//! datasets in `datasets.json`, held-out evaluation, and open-ended byte-by-byte generation.
//!
//! Every output is produced byte by byte from the learned tables and HDC projections; there are
//! no canned answers, templates, or intent classifiers anywhere in this module.

use crate::chaos_engine::{ChaosEngine, NUM_CHAINS};
use crate::context_tables::{ContextTables, TableLog};
use crate::datasets::{SampleSource, is_holdout};
use crate::hdc_memory::{BYTE_VOCAB, END_OF_SAMPLE, HDC_DIM, HISTORY_LEN, HdcMemory, NUM_CONCEPTS};
use anyhow::Result;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Configuration shared by every command.
#[derive(Clone, Debug)]
pub struct TrainerConfig {
    /// Path where the persistent brain checkpoint is stored.
    pub checkpoint_path: PathBuf,
    /// Path where the training progress log is appended.
    pub progress_log_path: PathBuf,
    /// Path of the JSON file that records how many samples of each dataset were consumed.
    pub progress_state_path: PathBuf,
    /// Bytes between console telemetry frames.
    pub telemetry_interval: usize,
    /// Time between automatic checkpoints while training.
    pub checkpoint_every: Duration,
    /// Length of the rolling READ/WRITE windows shown in telemetry.
    pub window_len: usize,
}

impl Default for TrainerConfig {
    fn default() -> Self {
        Self {
            checkpoint_path: PathBuf::from("checkpoints/logos_brain.bin"),
            progress_log_path: PathBuf::from("checkpoints/logos_progress.log"),
            progress_state_path: PathBuf::from("checkpoints/progreso.json"),
            telemetry_interval: 20_000,
            checkpoint_every: Duration::from_secs(10 * 60),
            window_len: 64,
        }
    }
}

/// When a training session stops by itself (it can always be stopped with Ctrl+C).
#[derive(Clone, Copy, Debug, Default)]
pub struct TrainLimits {
    pub max_bytes: Option<u64>,
    pub max_duration: Option<Duration>,
}

impl TrainLimits {
    /// Fraction of the session already done (bytes or time, whichever is further along), or 1
    /// when the session has no limit.
    fn progress(&self, bytes: u64, elapsed: Duration) -> f64 {
        let mut p: Option<f64> = None;
        if let Some(m) = self.max_bytes {
            p = Some(bytes as f64 / m.max(1) as f64);
        }
        if let Some(d) = self.max_duration {
            let t = elapsed.as_secs_f64() / d.as_secs_f64().max(1e-9);
            p = Some(p.map_or(t, |x| x.max(t)));
        }
        p.unwrap_or(1.0).min(1.0)
    }
}

/// One dataset in the training mix and how many samples it contributes per round.
pub struct WeightedSource {
    pub source: SampleSource,
    pub weight: usize,
}

/// Accumulated wall time of each part of the mirror cycle (`logos medir`).
#[derive(Clone, Copy, Debug, Default)]
pub struct StepTiming {
    pub steps: u64,
    pub swarm: f64,
    pub reread: f64,
    pub read: f64,
    pub plasticity: f64,
    pub total: f64,
}

/// The Project-Logos Mirror-Cycle Trainer.
pub struct LogosTrainer {
    pub config: TrainerConfig,
    pub memory: HdcMemory,
    pub chaos: ChaosEngine,
    /// Exponential moving averages of the three Vital Forces.
    pub ema_entropy: f32,
    pub ema_curiosity: f32,
    pub ema_friction: f32,
    pub ema_sync: f32,
    pub ema_accuracy: f32,
    /// When `Some`, `step_mirror_cycle` accumulates per-phase timings.
    pub timing: Option<StepTiming>,
    /// Generation temperature over the potentials: 0 = greedy (always the strongest byte).
    pub sample_temperature: f32,
    /// Plan-aware decoding (`--decodificar-plan λ`): at the start of a word, the next unwritten
    /// plan word is written whole if its first letter is within λ x (max - mean potential) of
    /// the best byte. `None` = plain decoding.
    pub plan_margin: Option<f32>,
    /// Words the model writes on its own between two plan words (`--plan-hueco`).
    pub plan_gap: usize,
}

/// Small piece of `HdcMemory` state that generation temporarily modifies.
struct GenerationSnapshot {
    conv_history: [u8; crate::hdc_memory::CONV_HISTORY_LEN],
    brace_depth: i32,
    paren_depth: i32,
    bracket_depth: i32,
}

/// Why [`LogosTrainer::generate_bytes`] stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// The model emitted the end-of-sample byte.
    EndByte,
    /// The model started another turn (` R: ` or ` P: `).
    Marker,
    /// The length limit was reached.
    Length,
}

impl LogosTrainer {
    pub fn new(config: TrainerConfig, memory: HdcMemory, chaos: ChaosEngine) -> Self {
        Self {
            config,
            memory,
            chaos,
            ema_entropy: 1.85,
            ema_curiosity: 0.25,
            ema_friction: 0.65,
            ema_sync: 0.20,
            ema_accuracy: 0.10,
            timing: None,
            sample_temperature: 0.0,
            plan_margin: None,
            plan_gap: 0,
        }
    }

    /// Loads the checkpoint if it exists. Returns `true` if a trained brain was loaded.
    pub fn load_checkpoint_if_present(&mut self) -> Result<bool> {
        if !self.config.checkpoint_path.exists() {
            return Ok(false);
        }
        self.memory.load_checkpoint(&self.config.checkpoint_path)?;
        Ok(true)
    }

    pub fn save_checkpoint(&self) -> Result<()> {
        self.memory.save_checkpoint(&self.config.checkpoint_path)
    }

    /// Reads `progreso.json` (samples consumed per dataset name).
    pub fn load_progress_state(&self) -> BTreeMap<String, u64> {
        Self::progress_from_path(&self.config.progress_state_path)
    }

    /// Reads a progress file without needing a trainer (used by `logos estado`).
    pub fn progress_from_path(path: &std::path::Path) -> BTreeMap<String, u64> {
        fs::read_to_string(path)
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default()
    }

    fn save_progress_state(&self, sources: &[WeightedSource]) -> Result<()> {
        let mut state = self.load_progress_state();
        for ws in sources {
            state.insert(ws.source.name.clone(), ws.source.consumed);
        }
        if let Some(parent) = self.config.progress_state_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(
            &self.config.progress_state_path,
            serde_json::to_string_pretty(&state)?,
        )?;
        Ok(())
    }

    /// Executes a single **Mirror Cycle (`Read <-> Write`)** step on incoming byte `target_byte`.
    pub fn step_mirror_cycle(&mut self, target_byte: u8) -> (u8, [u8; NUM_CHAINS]) {
        let t_start = Instant::now();
        let pre_history = self.memory.history;
        let prev1 = self.memory.prev_byte;
        let pre_read_state = self.memory.active_context.clone();

        // 1. SWARM COLLAPSE (WRITE / BABBLE): 10 Chaotic Chains interfere to emit a byte
        let scores = self.memory.component_scores(
            &self.memory.active_context,
            &self.memory.global_inertial_field,
            &self.memory.history,
        );
        let potentials = HdcMemory::mix_components(&scores, &self.memory.active_mix(&scores));
        let collapse = self
            .chaos
            .collapse_from_potentials(prev1, potentials, &mut self.memory);
        let emitted_byte = collapse.emitted_byte;
        let t_swarm = Instant::now();

        // 2. MIRROR RE-READ CHECK: What internal state would our emitted byte produce?
        let hypothetical_state = self.memory.probe_hypothetical_read(prev1, emitted_byte);
        let syntax_penalty = self.memory.syntactic_dissonance_penalty(emitted_byte);
        let t_reread = Instant::now();

        // 3. ACTUAL READ PHASE: Perturb conceptual graph G with the real byte from the stream.
        //    The mixer learns first, with the context (concept) it used to predict.
        self.memory.update_mixer(&scores, &potentials, target_byte);
        let (initial_surprise, compression_gain, _winning_concept) =
            self.memory.read_byte(target_byte);
        let t_read = Instant::now();

        // 4. COMPUTE THE THREE VITAL DYNAMICS FORCES (Zero Backpropagation):
        let mirror_cosine = self
            .memory
            .active_context
            .cosine_similarity(&hypothetical_state)
            .clamp(-1.0, 1.0);
        let state_contradiction = if emitted_byte == target_byte {
            0.0
        } else {
            (1.0 - mirror_cosine) * 0.5
        };

        let p_target = self.memory.empirical_byte_dist[target_byte as usize].max(1e-6);
        let p_emitted = self.memory.empirical_byte_dist[emitted_byte as usize].max(1e-6);
        let dist_divergence = ((p_target / p_emitted).ln().abs() * 0.15).clamp(0.0, 1.0);
        let byte_mismatch = if emitted_byte == target_byte { 0.0 } else { 0.42 };

        let friction_loss = (0.40 * state_contradiction
            + 0.18 * dist_divergence
            + byte_mismatch
            + syntax_penalty)
            .clamp(0.0, 1.0);

        let curiosity_reward =
            (initial_surprise * (0.35 + 0.65 * compression_gain) * 1.4).clamp(0.0, 1.0);

        let semantic_alignment = if emitted_byte == target_byte {
            1.0
        } else {
            mirror_cosine.max(0.0) * 0.45
        };
        let sync_reward =
            (collapse.sync_order * (0.40 + 0.60 * semantic_alignment)).clamp(0.0, 1.0);

        let plastic_gain = (0.45 + 0.85 * curiosity_reward + 1.15 * sync_reward).clamp(0.1, 2.5);

        // 5. LOCAL PLASTIC UPDATE across all horizons and the per-word bridge
        self.memory.apply_local_plasticity_full(
            &pre_history,
            target_byte,
            emitted_byte,
            &pre_read_state,
            plastic_gain,
            friction_loss,
        );
        let t_plastic = Instant::now();

        self.chaos
            .modulate_vital_forces(friction_loss, curiosity_reward, sync_reward);

        let hit = if emitted_byte == target_byte { 1.0 } else { 0.0 };
        self.ema_entropy = 0.98 * self.ema_entropy + 0.02 * collapse.branch_entropy;
        self.ema_curiosity = 0.98 * self.ema_curiosity + 0.02 * curiosity_reward;
        self.ema_friction = 0.98 * self.ema_friction + 0.02 * friction_loss;
        self.ema_sync = 0.98 * self.ema_sync + 0.02 * sync_reward;
        self.ema_accuracy = 0.99 * self.ema_accuracy + 0.01 * hit;

        if let Some(t) = self.timing.as_mut() {
            t.steps += 1;
            t.swarm += (t_swarm - t_start).as_secs_f64();
            t.reread += (t_reread - t_swarm).as_secs_f64();
            t.read += (t_read - t_reread).as_secs_f64();
            t.plasticity += (t_plastic - t_read).as_secs_f64();
            t.total += t_start.elapsed().as_secs_f64();
        }

        (emitted_byte, collapse.chain_candidates)
    }

    // -----------------------------------------------------------------------------------------
    // Training
    // -----------------------------------------------------------------------------------------

    /// Streams the weighted dataset mix through the mirror cycle until a limit is reached or
    /// `stop` is raised (Ctrl+C). Saves the checkpoint and the per-dataset progress on exit.
    pub fn train(
        &mut self,
        sources: &mut [WeightedSource],
        limits: TrainLimits,
        stop: Arc<AtomicBool>,
    ) -> Result<()> {
        self.memory.learning_enabled = true;
        let start = Instant::now();
        let mut last_save = Instant::now();
        let mut session_bytes: u64 = 0;
        let mut next_telemetry = self.config.telemetry_interval as u64;
        let mut read_window: Vec<u8> = Vec::with_capacity(self.config.window_len);
        let mut write_window: Vec<u8> = Vec::with_capacity(self.config.window_len);

        println!("==========================================================================================");
        println!("  PROJECT-LOGOS :: ENTRENAMIENTO (D=8192 | K=10 | Horizontes 1B..48B | Puente por palabra)");
        println!(
            "  Cerebro: '{}' | Ctrl+C guarda y sale",
            self.config.checkpoint_path.display()
        );
        for ws in sources.iter() {
            let len = ws
                .source
                .known_len()
                .map(|n| format!("{} muestras", n))
                .unwrap_or_else(|| "streaming".to_string());
            println!(
                "  · {:<20} peso {} | {} | reanuda en la muestra {}{}",
                ws.source.name,
                ws.weight,
                len,
                ws.source.consumed,
                pass_budget_note(&ws.source)
            );
        }
        println!("==========================================================================================");

        let mut cursor = MixCursor::new(sources);
        loop {
            if stop.load(Ordering::Relaxed) {
                println!("
[Ctrl+C] Deteniendo y guardando...");
                break;
            }
            if limits.max_bytes.is_some_and(|m| session_bytes >= m)
                || limits.max_duration.is_some_and(|d| start.elapsed() >= d)
            {
                break;
            }

            let progress = limits.progress(session_bytes, start.elapsed());
            let Some(sample) = next_mixed_sample(sources, &mut cursor, progress)? else {
                println!("
[Datos] Todos los datasets dieron sus vueltas permitidas (max_vueltas).");
                break;
            };
            for byte in sample.bytes() {
                let (emitted, candidates) = self.step_mirror_cycle(byte);
                session_bytes += 1;
                push_window(&mut read_window, byte, self.config.window_len);
                push_window(&mut write_window, emitted, self.config.window_len);

                if session_bytes >= next_telemetry {
                    next_telemetry += self.config.telemetry_interval as u64;
                    self.print_telemetry(
                        session_bytes,
                        start.elapsed(),
                        &read_window,
                        &write_window,
                        &candidates,
                    );
                }
            }

            if last_save.elapsed() >= self.config.checkpoint_every {
                self.save_all(sources, session_bytes, start.elapsed())?;
                last_save = Instant::now();
            }
        }

        // No-Drop Law: the 10 chains are not saved, so absorb them before saving.
        for k in 0..NUM_CHAINS {
            let state = self.chaos.chains[k].state_hv.clone();
            self.memory.absorb_discarded_state(&state, 0.0025);
        }
        self.save_all(sources, session_bytes, start.elapsed())?;
        println!("==========================================================================================");
        println!(
            "  Sesión terminada: {} bytes en {:.1} min | Total aprendido: {} bytes | Acierto espejo: {:.1}%",
            session_bytes,
            start.elapsed().as_secs_f64() / 60.0,
            self.memory.total_steps_trained,
            self.ema_accuracy * 100.0
        );
        println!("==========================================================================================");
        Ok(())
    }

    /// Multi-stream training. `workers` readers each get their own copy of the brain and their
    /// own stream state, and read different samples during a round (`round_bytes` each, in
    /// parallel threads). After every round their learning is merged into `self.memory`
    /// (see [`HdcMemory::merge_learning`]) and copied back to every reader.
    /// With a fixed seed the result does not depend on thread timing.
    pub fn train_parallel(
        &mut self,
        sources: &mut [WeightedSource],
        limits: TrainLimits,
        stop: Arc<AtomicBool>,
        workers: usize,
        round_bytes: usize,
        seed: u64,
    ) -> Result<()> {
        let workers = workers.max(1);
        self.memory.learning_enabled = true;
        let mut readers: Vec<LogosTrainer> = (0..workers)
            .map(|k| {
                let chaos = ChaosEngine::with_seed(seed as u128 + k as u128);
                let mut memory = self.memory.clone();
                // Readers share the context tables (read-only during a round) and write their
                // changes to a log that is applied after the round.
                memory.table_log = Some(TableLog::default());
                LogosTrainer::new(self.config.clone(), memory, chaos)
            })
            .collect();
        // Small stand-in the readers hold while the merge needs the real tables to itself.
        let placeholder = Arc::new(ContextTables::new(1 << 16));

        println!("==========================================================================================");
        println!(
            "  PROJECT-LOGOS :: ENTRENAMIENTO EN PARALELO ({} lectores, rondas de {} KB por lector)",
            workers,
            round_bytes / 1024
        );
        println!(
            "  Cerebro: '{}' | Ctrl+C guarda y sale",
            self.config.checkpoint_path.display()
        );
        for ws in sources.iter() {
            println!(
                "  · {:<20} peso {} | reanuda en la muestra {}{}",
                ws.source.name,
                ws.weight,
                ws.source.consumed,
                pass_budget_note(&ws.source)
            );
        }
        println!("==========================================================================================");

        let start = Instant::now();
        let mut last_save = Instant::now();
        let mut session_bytes: u64 = 0;
        let mut next_telemetry = self.config.telemetry_interval as u64;
        let mut cursor = MixCursor::new(sources);
        let mut merge_time = 0.0f64;

        loop {
            if stop.load(Ordering::Relaxed) {
                println!("\n[Ctrl+C] Deteniendo y guardando...");
                break;
            }
            if limits.max_duration.is_some_and(|d| start.elapsed() >= d) {
                break;
            }
            let budget = match limits.max_bytes {
                Some(m) if session_bytes >= m => break,
                Some(m) => (((m - session_bytes) as usize).div_ceil(workers)).min(round_bytes),
                None => round_bytes,
            };

            // 1. Hand out this round's samples, following the dataset weights.
            let mut batches: Vec<Vec<String>> = vec![Vec::new(); workers];
            let mut handed_out = session_bytes;
            for batch in batches.iter_mut() {
                let mut bytes = 0usize;
                while bytes < budget {
                    let progress = limits.progress(handed_out, start.elapsed());
                    let Some(sample) = next_mixed_sample(sources, &mut cursor, progress)? else {
                        break;
                    };
                    bytes += sample.len();
                    handed_out += sample.len() as u64;
                    batch.push(sample);
                }
            }

            if batches.iter().all(|b| b.is_empty()) {
                println!("\n[Datos] Todos los datasets dieron sus vueltas permitidas (max_vueltas).");
                break;
            }

            // 2. Every reader learns from its own samples, in parallel.
            let stop_ref = &stop;
            let processed: Vec<u64> = std::thread::scope(|scope| {
                let handles: Vec<_> = readers
                    .iter_mut()
                    .zip(batches.iter())
                    .map(|(reader, batch)| {
                        std::thread::Builder::new()
                            .stack_size(64 * 1024 * 1024)
                            .spawn_scoped(scope, move || {
                                let mut n = 0u64;
                                for sample in batch {
                                    if stop_ref.load(Ordering::Relaxed) {
                                        break;
                                    }
                                    if reader.memory.oracle_mode {
                                        reader.memory.set_oracle_from_sample(sample);
                                    }
                                    for byte in sample.bytes() {
                                        reader.step_mirror_cycle(byte);
                                        n += 1;
                                    }
                                }
                                n
                            })
                            .expect("no se pudo crear un hilo lector")
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap_or(0)).collect()
            });
            session_bytes += processed.iter().sum::<u64>();

            // 3. Merge what they learned and give everyone the merged brain. The table logs
            //    are applied in reader order, so the result does not depend on thread timing.
            let t_merge = Instant::now();
            {
                let mut logs: Vec<TableLog> = Vec::with_capacity(workers);
                for r in readers.iter_mut() {
                    logs.push(r.memory.table_log.take().unwrap_or_default());
                    r.memory.tables = Arc::clone(&placeholder);
                }
                let log_refs: Vec<&TableLog> = logs.iter().collect();
                Arc::get_mut(&mut self.memory.tables)
                    .expect("las tablas siguen compartidas al fusionar")
                    .apply_logs(&log_refs);
                let refs: Vec<&HdcMemory> = readers.iter().map(|r| &r.memory).collect();
                self.memory.merge_learning(&refs);
                for (r, mut log) in readers.iter_mut().zip(logs) {
                    log.clear();
                    r.memory.table_log = Some(log);
                    r.memory.tables = Arc::clone(&self.memory.tables);
                }
            }
            let base = &self.memory;
            readers.par_iter_mut().for_each(|r| r.memory.copy_learning_from(base));
            merge_time += t_merge.elapsed().as_secs_f64();

            let n = workers as f32;
            self.ema_entropy = readers.iter().map(|r| r.ema_entropy).sum::<f32>() / n;
            self.ema_curiosity = readers.iter().map(|r| r.ema_curiosity).sum::<f32>() / n;
            self.ema_friction = readers.iter().map(|r| r.ema_friction).sum::<f32>() / n;
            self.ema_sync = readers.iter().map(|r| r.ema_sync).sum::<f32>() / n;
            self.ema_accuracy = readers.iter().map(|r| r.ema_accuracy).sum::<f32>() / n;

            if session_bytes >= next_telemetry {
                next_telemetry = session_bytes + self.config.telemetry_interval as u64;
                let elapsed = start.elapsed().as_secs_f64().max(1e-6);
                let probe = readers[0].generate(None, 60, true);
                println!(
                    "\n[{:>10} bytes (total {:>11}) | {:>6.0} B/s | fusión {:.0}% del tiempo] H_swarm: {:.3} | R_cur: {:.3} | L_fric: {:.3} | R_sync: {:.3} | Acierto: {:>4.1}%",
                    session_bytes,
                    self.memory.total_steps_trained,
                    session_bytes as f64 / elapsed,
                    100.0 * merge_time / elapsed,
                    self.ema_entropy,
                    self.ema_curiosity,
                    self.ema_friction,
                    self.ema_sync,
                    self.ema_accuracy * 100.0
                );
                println!("  └─ CONTINÚA (lector 1): \"{}\"", visible(probe.as_bytes()));
            }

            if last_save.elapsed() >= self.config.checkpoint_every {
                self.save_all(sources, session_bytes, start.elapsed())?;
                last_save = Instant::now();
            }
        }

        // No-Drop Law: reader 1 continues as the saved stream; the other readers' stream
        // states and every reader's 10 chains are absorbed into the inertial field.
        for (k, reader) in readers.iter().enumerate() {
            if k == 0 {
                self.memory.adopt_stream_state(&reader.memory);
            } else {
                self.memory.absorb_discarded_state(&reader.memory.active_context, 0.0025);
                self.memory.absorb_discarded_state(&reader.memory.ngram_trace, 0.0025);
            }
            for chain in reader.chaos.chains.iter() {
                self.memory.absorb_discarded_state(&chain.state_hv, 0.0025);
            }
        }
        self.save_all(sources, session_bytes, start.elapsed())?;
        let elapsed = start.elapsed().as_secs_f64().max(1e-6);
        println!("==========================================================================================");
        println!(
            "  Sesión terminada: {} bytes en {:.1} min ({:.0} B/s, fusión {:.0}% del tiempo) | Total aprendido: {} bytes",
            session_bytes,
            elapsed / 60.0,
            session_bytes as f64 / elapsed,
            100.0 * merge_time / elapsed,
            self.memory.total_steps_trained
        );
        println!("==========================================================================================");
        Ok(())
    }

    fn save_all(
        &self,
        sources: &[WeightedSource],
        session_bytes: u64,
        elapsed: Duration,
    ) -> Result<()> {
        self.save_checkpoint()?;
        self.save_progress_state(sources)?;
        self.append_progress_log(session_bytes, elapsed);
        println!(
            "  💾 [Guardado] '{}' (bytes aprendidos: {})",
            self.config.checkpoint_path.display(),
            self.memory.total_steps_trained
        );
        Ok(())
    }

    fn print_telemetry(
        &mut self,
        session_bytes: u64,
        elapsed: Duration,
        read_window: &[u8],
        write_window: &[u8],
        candidates: &[u8; NUM_CHAINS],
    ) {
        let bps = session_bytes as f64 / elapsed.as_secs_f64().max(1e-6);
        let device_energy = self.memory.compute_tensor_concept_energy().unwrap_or(0.0);
        let candidates_str: String = candidates.iter().map(|&b| printable(b)).collect();
        // Probe: let the model continue the bytes it is reading right now.
        let probe = self.generate(None, 60, true);

        println!(
            "\n[{:>10} bytes (total {:>11}) | {:>6.0} B/s] H_swarm: {:.3} | R_cur: {:.3} | L_fric: {:.3} | R_sync: {:.3} | Acierto: {:>4.1}%",
            session_bytes,
            self.memory.total_steps_trained,
            bps,
            self.ema_entropy,
            self.ema_curiosity,
            self.ema_friction,
            self.ema_sync,
            self.ema_accuracy * 100.0,
        );
        println!(
            "  ├─ Campo No-Drop: {:>6.2} (fantasmas {:>10}) | Resonancia Candle: {:.4} | 10 ramas: [{}]",
            self.memory.global_inertial_field.norm(),
            self.memory.absorbed_ghost_states,
            device_energy,
            candidates_str
        );
        println!("  ├─ LEE      (X)  : \"{}\"", visible(read_window));
        println!("  ├─ ESCRIBE  (X̂)  : \"{}\"", visible(write_window));
        println!("  └─ CONTINÚA      : \"{}\"", visible(probe.as_bytes()));
    }

    fn append_progress_log(&self, session_bytes: u64, elapsed: Duration) {
        if let Some(parent) = self.config.progress_log_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.config.progress_log_path)
        {
            let _ = writeln!(
                f,
                "[total {:>11} | sesión {:>10} bytes en {:>6.1} min] Acierto: {:>5.1}% | H_swarm: {:.3} | R_cur: {:.3} | L_fric: {:.3} | R_sync: {:.3} | Fantasmas: {}",
                self.memory.total_steps_trained,
                session_bytes,
                elapsed.as_secs_f64() / 60.0,
                self.ema_accuracy * 100.0,
                self.ema_entropy,
                self.ema_curiosity,
                self.ema_friction,
                self.ema_sync,
                self.memory.absorbed_ghost_states
            );
        }
    }

    // -----------------------------------------------------------------------------------------
    // Evaluation on held-out samples
    // -----------------------------------------------------------------------------------------

    /// Measures next-byte prediction on samples that were never used for training
    /// (one in every `HOLDOUT_EVERY` of each dataset). Does not modify the saved checkpoint.
    ///
    /// Potentials become probabilities with a softmax whose temperature is fitted on one half of
    /// the held-out samples (calibration) and reported on the other half, so the reported
    /// bits per byte never see their own fitting data.
    pub fn evaluate(&mut self, sources: &mut [WeightedSource], samples_per_source: usize) -> Result<()> {
        self.memory.learning_enabled = false;
        let n_cfg = ABLATIONS.len();

        // Collect held-out samples: even ones calibrate the temperature, odd ones are reported.
        let mut calib: Vec<Vec<String>> = Vec::new();
        let mut report: Vec<Vec<String>> = Vec::new();
        for ws in sources.iter_mut() {
            let (mut c, mut r) = (Vec::new(), Vec::new());
            let mut scanned = 0u64;
            let scan_limit = (2 * samples_per_source as u64 + 2) * crate::datasets::HOLDOUT_EVERY * 2;
            while r.len() < samples_per_source && scanned < scan_limit {
                let (ord, sample) = ws.source.next_sample()?;
                scanned += 1;
                if !is_holdout(ord) {
                    continue;
                }
                if c.len() <= r.len() {
                    c.push(sample);
                } else {
                    r.push(sample);
                }
            }
            calib.push(c);
            report.push(r);
        }

        // 1. Calibration pass: store potentials of every configuration, then fit temperatures.
        let mut stored: Vec<Vec<([f32; BYTE_VOCAB], u8)>> = vec![Vec::new(); n_cfg];
        for samples in &calib {
            let mut budget = CALIBRATION_BYTES_PER_SOURCE;
            for sample in samples {
                if budget == 0 {
                    break;
                }
                self.walk_sample(sample, |_, pots, target, _, _| {
                    if budget > 0 {
                        for (k, p) in pots.iter().enumerate() {
                            stored[k].push((*p, target));
                        }
                        budget -= 1;
                    }
                });
            }
        }
        let temps: Vec<f64> = stored.par_iter().map(|data| fit_temperature(data)).collect();
        let calib_bytes = stored[0].len();
        drop(stored);

        // 2. Report pass.
        println!("==========================================================================================");
        println!("  EVALUACIÓN con muestras reservadas (nunca entrenadas)");
        println!("  BPB = bits por byte (menor es mejor; 8 = no sabe nada). Temperatura ajustada en otra");
        println!("  mitad de las muestras reservadas ({} bytes). 'gzip' = deflate -9 de cada muestra por", calib_bytes);
        println!("  separado: no sabe nada del entrenamiento; el modelo debería superarlo con holgura.");
        println!("==========================================================================================");
        println!(
            "  {:<18} {:>8} | {:>9} {:>9} | {:>8} {:>8} {:>9}",
            "dataset", "bytes", "BPB", "BPB gzip", "argmax", "enjambre", "constante"
        );
        let mut grand = EvalAcc::new(n_cfg);
        // Per dataset: bytes where each sparse table had the context (4..48 B over all bytes,
        // bridge over answer bytes).
        let mut found: Vec<(String, [u64; 9], u64, u64)> = Vec::new();
        for (si, ws) in sources.iter().enumerate() {
            let mut acc = EvalAcc::new(n_cfg);
            let mut hit_counts = [0u64; 9];
            let constant_byte = argmax(&self.memory.empirical_byte_dist);
            for sample in &report[si] {
                self.walk_sample(sample, |predicted, pots, target, in_answer, hits| {
                    acc.bytes += 1;
                    for (h, &x) in hit_counts.iter_mut().zip(hits.iter()) {
                        *h += x as u64;
                    }
                    acc.swarm_hits += (predicted == target) as u64;
                    acc.constant_hits += (constant_byte == target) as u64;
                    if in_answer {
                        acc.answer_bytes += 1;
                    }
                    for (k, p) in pots.iter().enumerate() {
                        let nll = nll_at(p, target, temps[k]);
                        acc.nll[k] += nll;
                        acc.argmax_hits[k] += (argmax(p) == target) as u64;
                        if in_answer {
                            acc.answer_nll[k] += nll;
                        }
                    }
                });
            }
            // Each sample compressed on its own, as the model also reads each one from scratch.
            acc.gzip_bits = report[si].iter().map(|smp| deflate_bits(smp.as_bytes())).sum();
            println!(
                "  {:<18} {:>8} | {:>9.3} {:>9.3} | {:>7.1}% {:>7.1}% {:>8.1}%",
                ws.source.name,
                acc.bytes,
                acc.bpb(0),
                acc.gzip_bits / acc.bytes.max(1) as f64,
                acc.pct(acc.argmax_hits[0]),
                acc.pct(acc.swarm_hits),
                acc.pct(acc.constant_hits)
            );
            found.push((ws.source.name.clone(), hit_counts, acc.bytes, acc.answer_bytes));
            grand.add(&acc);
        }
        println!("------------------------------------------------------------------------------------------");
        println!(
            "  {:<18} {:>8} | {:>9.3} {:>9.3} | {:>7.1}% {:>7.1}% {:>8.1}%",
            "TOTAL",
            grand.bytes,
            grand.bpb(0),
            grand.gzip_bits / grand.bytes.max(1) as f64,
            grand.pct(grand.argmax_hits[0]),
            grand.pct(grand.swarm_hits),
            grand.pct(grand.constant_hits)
        );

        println!("\n  CONTEXTOS ENCONTRADOS en las tablas (% de bytes; el puente, % de bytes de respuesta)");
        println!(
            "  {:<18} {:>6} {:>6} {:>6} {:>6} {:>6} {:>7} {:>6} {:>6} {:>7}",
            "dataset", "4B", "7B", "12B", "24B", "48B", "puente", "pal2", "palP", "puente2"
        );
        for (name, h, bytes, answer) in &found {
            let pct = |x: u64, n: u64| 100.0 * x as f64 / n.max(1) as f64;
            println!(
                "  {:<18} {:>5.1}% {:>5.1}% {:>5.1}% {:>5.1}% {:>5.1}% {:>6.1}% {:>5.1}% {:>5.1}% {:>6.1}%",
                name,
                pct(h[0], *bytes),
                pct(h[1], *bytes),
                pct(h[2], *bytes),
                pct(h[3], *bytes),
                pct(h[4], *bytes),
                pct(h[5], *answer),
                pct(h[6], *bytes),
                pct(h[7], *answer),
                pct(h[8], *answer)
            );
        }

        println!("\n  ABLACIÓN (mismo cerebro, se apaga un componente al predecir; BPB total y en respuestas)");
        println!(
            "  {:<14} {:>7} {:>9} {:>9} {:>10} {:>9}",
            "config", "temp", "BPB", "Δ", "BPB resp.", "Δ resp."
        );
        for (k, (name, _)) in ABLATIONS.iter().enumerate() {
            println!(
                "  {:<14} {:>7.3} {:>9.3} {:>+9.3} {:>10.3} {:>+9.3}",
                name,
                temps[k],
                grand.bpb(k),
                grand.bpb(k) - grand.bpb(0),
                grand.answer_bpb(k),
                grand.answer_bpb(k) - grand.answer_bpb(0)
            );
        }
        println!("  (Δ positivo = el componente apagado sí aportaba; Δ ≈ 0 = no aporta.)");
        let wins = &self.memory.concept_wins;
        let total_wins: u64 = wins.iter().sum();
        let used = wins.iter().filter(|&&w| w > 0).count();
        let entropy: f64 = wins
            .iter()
            .filter(|&&w| w > 0)
            .map(|&w| {
                let p = w as f64 / total_wins.max(1) as f64;
                -p * p.ln()
            })
            .sum();
        println!(
            "  Nodos conceptuales durante la evaluación: {} de {} ganaron alguna vez; equivalentes en uso: {:.1}",
            used,
            wins.len(),
            entropy.exp()
        );
        let occ: Vec<String> = self
            .memory
            .tables
            .occupancy()
            .iter()
            .map(|(name, used, total, _, _)| {
                format!("{} {:.1}% de {:.1} M", name, 100.0 * *used as f64 / *total as f64, *total as f64 / 1e6)
            })
            .collect();
        println!("  Ocupación de las tablas dispersas: {}", occ.join(" | "));
        println!(
            "  Nota: los nodos conceptuales no tienen camino directo a la salida; solo influyen a través\n  del campo inercial que alimenta el estado 'hdc'. 'sin hdc' cubre los dos."
        );
        let names: Vec<String> = sources.iter().map(|ws| ws.source.name.clone()).collect();
        self.generation_report(&names, &report, temps[0] as f32);
        Ok(())
    }

    /// Answers every held-out question with several decodings and measures the answers
    /// against the real ones (see [`GenAcc`]).
    fn generation_report(&mut self, names: &[String], report: &[Vec<String>], fitted_temp: f32) {
        let saved_temp = self.sample_temperature;
        println!("\n  GENERACIÓN: respuestas a las preguntas reservadas (hasta {} bytes cada una)", GEN_EVAL_LEN);
        println!("  fin = cómo terminó (byte de fin / empezó otro turno ' R: ' o ' P: ' / llegó al límite);");
        println!("  idioma = mismo idioma que la respuesta real; F1 = palabras de contenido en común con ella;");
        println!("  repet. = trigramas de palabras repetidos dentro de la respuesta. Compara versiones, no es nota absoluta.");
        println!("  0x03 agot. = terminó con el byte de fin y el plan ya escrito entero; cubre = parte del plan escrita.");
        println!(
            "  {:<22} {:>4} {:>6} {:>6} {:>6} {:>7} {:>6} {:>7} {:>6} {:>6} {:>6}",
            "decodificación", "n", "0x03", "turno", "límite", "idioma", "F1", "repet.", "bytes", "agot.", "cubre"
        );
        let mut examples: Vec<String> = Vec::new();
        let mut plan_line = String::new();
        for &factor in GEN_EVAL_FACTORS.iter() {
            self.sample_temperature = factor * fitted_temp;
            let label = if factor == 0.0 && self.plan_margin.is_some() {
                format!("voraz + plan λ={} h={}", self.plan_margin.unwrap_or(0.0), self.plan_gap)
            } else if factor == 0.0 {
                "voraz".to_string()
            } else {
                format!("muestreo T={:.2} (×{:.1})", factor * fitted_temp, factor)
            };
            let mut acc = GenAcc::default();
            for (si, samples) in report.iter().enumerate() {
                let mut first = true;
                for sample in samples {
                    let Some(idx) = sample.find(" R: ") else { continue };
                    let question = sample[..idx].trim_start_matches("P: ").to_string();
                    let reference = sample[idx + 4..].trim_end_matches(char::from(END_OF_SAMPLE));
                    if self.memory.oracle_mode {
                        self.memory.set_oracle_from_answer(reference);
                    }
                    self.read_input(&format!("P: {} R: ", question));
                    acc.add_plan(&self.memory, reference);
                    let (bytes, reason) = self.generate_bytes(Some(&question), GEN_EVAL_LEN, true);
                    let answer = String::from_utf8_lossy(&bytes).into_owned();
                    acc.add(&answer, reference, reason);
                    acc.add_coverage(&self.memory, reason);
                    if first {
                        first = false;
                        let short: String = answer.trim().chars().take(150).collect();
                        let q: String = question.chars().take(70).collect();
                        examples.push(format!("  [{}] {} | {}\n      → {}", label, names[si], q, short.replace('\n', " ")));
                    }
                }
            }
            if acc.n == 0 {
                println!("  (ningún dataset de conversación entre los evaluados)");
                break;
            }
            let pct = |x: u64| 100.0 * x as f64 / acc.n as f64;
            println!(
                "  {:<22} {:>4} {:>5.0}% {:>5.0}% {:>5.0}% {:>6.0}% {:>6.3} {:>6.1}% {:>6.0} {:>5.0}% {:>5.0}%",
                label,
                acc.n,
                pct(acc.end_byte),
                pct(acc.marker),
                pct(acc.length),
                100.0 * acc.lang_ok as f64 / acc.lang_n.max(1) as f64,
                acc.f1_sum / acc.n as f64,
                100.0 * acc.rep_sum / acc.n as f64,
                acc.len_sum as f64 / acc.n as f64,
                pct(acc.end_used_up),
                100.0 * acc.coverage_sum / acc.planned.max(1) as f64
            );
            if factor == 0.0 {
                plan_line = format!(
                    "  PLAN (antes de generar): {:.0}% de las preguntas tienen plan, {:.1} palabras de media; \
                     precisión {:.2} (palabras del plan que están entre las clave de la respuesta real), \
                     recall {:.2} (palabras clave reales que predijo el plan)",
                    pct(acc.planned),
                    acc.plan_len_sum as f64 / acc.planned.max(1) as f64,
                    acc.plan_precision_sum / acc.planned.max(1) as f64,
                    acc.plan_recall_sum / acc.recall_n.max(1) as f64
                );
            }
        }
        if !plan_line.is_empty() {
            println!("{}", plan_line);
        }
        if !examples.is_empty() {
            println!("\n  Ejemplos (primera pregunta reservada de cada dataset):");
            for e in &examples {
                println!("{}", e);
            }
        }
        self.sample_temperature = saved_temp;
    }

    /// Reads one held-out sample byte by byte. Before each byte, `f` receives the swarm's
    /// prediction, the potentials of every ablation configuration, the true byte, and whether
    /// the byte belongs to an answer (`R: ...`).
    fn walk_sample<F>(&mut self, sample: &str, mut f: F)
    where
        F: FnMut(u8, &[[f32; BYTE_VOCAB]], u8, bool, [bool; 9]),
    {
        self.memory.reset_stream_state();
        if self.memory.oracle_mode {
            self.memory.set_oracle_from_sample(sample);
        }
        self.memory.read_byte(END_OF_SAMPLE);
        let mut pots = vec![[0.0f32; BYTE_VOCAB]; ABLATIONS.len()];
        for target in sample.bytes() {
            let prev = self.memory.prev_byte;
            let in_answer = self.memory.in_response_segment;
            let scores = self.memory.component_scores(
                &self.memory.active_context,
                &self.memory.global_inertial_field,
                &self.memory.history,
            );
            for (k, (_, off)) in ABLATIONS.iter().enumerate() {
                let mut w = self.memory.active_mix(&scores);
                for &i in off.iter() {
                    w[i] = 0.0;
                }
                pots[k] = HdcMemory::mix_components(&scores, &w);
            }
            let predicted = self.chaos.step_and_collapse(prev, &mut self.memory).emitted_byte;
            f(predicted, &pots, target, in_answer, scores.hits);
            self.memory.read_byte(target);
        }
    }

    /// Times each phase of the mirror cycle on `data` (after `warmup` bytes) and prints a table.
    pub fn benchmark(&mut self, data: &[u8], warmup: usize) {
        for &b in data.iter().take(warmup) {
            self.step_mirror_cycle(b);
        }
        self.timing = Some(StepTiming::default());
        let wall = Instant::now();
        for &b in data.iter().skip(warmup) {
            self.step_mirror_cycle(b);
        }
        let wall = wall.elapsed().as_secs_f64();
        let t = self.timing.take().unwrap_or_default();

        // The projection runs inside the swarm; time it on its own for the breakdown.
        let reps = 300usize;
        let p0 = Instant::now();
        for _ in 0..reps {
            let p = self.memory.project_state_to_byte_potentials(
                &self.memory.active_context,
                self.memory.prev2_byte,
                self.memory.prev_byte,
            );
            std::hint::black_box(p);
        }
        let proj = p0.elapsed().as_secs_f64() / reps as f64;

        let n = t.steps.max(1) as f64;
        let us = |x: f64| x / n * 1e6;
        let other = t.total - t.swarm - t.reread - t.read - t.plasticity;
        println!("==========================================================================================");
        println!("  MEDICIÓN DE VELOCIDAD ({} bytes medidos tras {} de calentamiento)", t.steps, warmup);
        println!("==========================================================================================");
        println!("  lectura (read_byte)            {:>9.1} µs/byte", us(t.read));
        println!("  enjambre de 10 cadenas         {:>9.1} µs/byte", us(t.swarm));
        println!("    └─ de ello, la proyección    {:>9.1} µs/byte (medida aparte)", proj * 1e6);
        println!("  re-lectura hipotética          {:>9.1} µs/byte", us(t.reread));
        println!("  plasticidad                    {:>9.1} µs/byte", us(t.plasticity));
        println!("  resto (fuerzas vitales, EMA)   {:>9.1} µs/byte", us(other));
        println!("  ---------------------------------------------");
        println!("  TOTAL                          {:>9.1} µs/byte", us(t.total));
        println!(
            "  Velocidad real                 {:>9.0} B/s  ({:.2} KB/s)",
            t.steps as f64 / wall,
            t.steps as f64 / wall / 1024.0
        );
    }

    // -----------------------------------------------------------------------------------------
    // Generation
    // -----------------------------------------------------------------------------------------

    /// Reads `input` (prefixed by an end-of-sample byte, exactly as samples look during
    /// training) through the swarm + HDC memory without learning from it.
    /// Public wrapper of `read_input` (experiments).
    pub fn read_input_pub(&mut self, input: &str) {
        self.read_input(input);
    }

    fn read_input(&mut self, input: &str) -> (f32, f32, f32, usize) {
        self.memory.learning_enabled = false;
        self.memory.reset_stream_state();
        let mut total_surprise = 0.0f32;
        let mut total_sync = 0.0f32;
        let mut total_entropy = 0.0f32;
        let mut winning_concept = 0usize;
        let bytes: Vec<u8> = std::iter::once(END_OF_SAMPLE).chain(input.bytes()).collect();
        for &b in &bytes {
            let prev = self.memory.prev_byte;
            let collapse = self.chaos.step_and_collapse(prev, &mut self.memory);
            let (surprise, _gain, node) = self.memory.read_byte(b);
            total_surprise += surprise;
            total_sync += collapse.sync_order;
            total_entropy += collapse.branch_entropy;
            winning_concept = node;
        }
        let n = bytes.len() as f32;
        (
            total_surprise / n,
            total_sync / n,
            total_entropy / n,
            winning_concept,
        )
    }

    /// Generates up to `max_len` bytes from the current memory state, choosing at every step the
    /// byte with the strongest learned potential plus the 10-chain phase interference.
    /// Stops early when the model itself emits the end-of-sample byte (if `stop_at_end`).
    /// `prompt_text` (if any) adds an intent hypervector to the anchor that steers generation.
    pub fn generate(&mut self, prompt_text: Option<&str>, max_len: usize, stop_at_end: bool) -> String {
        let (bytes, _) = self.generate_bytes(prompt_text, max_len, stop_at_end);
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Like [`Self::generate`], returning the raw bytes and why generation stopped.
    ///
    /// Each byte: the learned potentials, minus the anti-loop penalty, plus the 10-chain phase
    /// interference. With `sample_temperature` 0 the strongest wins (greedy); above 0 a byte is
    /// drawn with probability proportional to exp(wave / T), the uniform number coming from the
    /// chains' phases (deterministic, no `rand`). With `stop_at_end`, generation also ends when
    /// the model writes a protocol marker (` R: ` or ` P: `, i.e. it starts another turn): the
    /// marker is not part of the answer.
    pub fn generate_bytes(
        &mut self,
        prompt_text: Option<&str>,
        max_len: usize,
        stop_at_end: bool,
    ) -> (Vec<u8>, StopReason) {
        let snapshot = GenerationSnapshot {
            conv_history: self.memory.conv_history,
            brace_depth: self.memory.brace_depth,
            paren_depth: self.memory.paren_depth,
            bracket_depth: self.memory.bracket_depth,
        };

        let mut prompt_anchor = self.memory.active_context.clone();
        if let Some(text) = prompt_text {
            let intent_hv = self.memory.encode_intent_hypervector(text);
            prompt_anchor.bundle_weighted(&intent_hv, 0.65, 0.35);
        }

        let mut out_bytes: Vec<u8> = Vec::with_capacity(max_len);
        let mut reason = StopReason::Length;
        let mut probe_history = self.memory.history;
        let mut probe_state = self.memory.active_context.clone();
        let mut probe_ngram = self.memory.ngram_trace.clone();
        let mut recent_dodecagrams: Vec<(usize, u8)> = Vec::with_capacity(max_len);
        let concept_seed = self.memory.history.iter().map(|&b| b as usize).sum::<usize>();
        let temperature = self.sample_temperature;
        let mut stream_hash = 0xCBF2_9CE4_8422_2325u64;
        let mut waves = [f32::NEG_INFINITY; BYTE_VOCAB];
        // Plan word being written (spelling, next position), with plan-aware decoding.
        let mut committed: Option<(Vec<u8>, usize)> = None;
        // Words written since the last plan word (starts high: the first one can be a plan word).
        let mut free_words = usize::MAX / 2;

        for step in 0..max_len {
            let potentials =
                self.memory
                    .project_state_open_ended(&probe_state, &prompt_anchor, &probe_history);
            let dodeca_bucket =
                crate::context_tables::context_key(&probe_history, 0x0C00_0000_0000_000C) as usize;
            let prev_b = probe_history[HISTORY_LEN - 1];

            // Anti-loop penalty, relative to the scale of the potentials so it works whatever
            // the learned mixing weights are: half the gap between the best and the mean
            // candidate, once per earlier time this byte followed the same 12-byte context.
            let max_p = potentials.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
            let mean_p = potentials.iter().sum::<f32>() / BYTE_VOCAB as f32;
            let repeat_penalty = 0.5 * (max_p - mean_p).max(1e-3);

            let mut best_b = b' ';
            let mut best_score = f32::NEG_INFINITY;
            for (b, &base_p) in potentials.iter().enumerate() {
                let cand = b as u8;
                waves[b] = f32::NEG_INFINITY;
                // Printable ASCII, newline, UTF-8 bytes and the end-of-sample byte are allowed
                if cand < 0x20 && cand != b'\n' && cand != END_OF_SAMPLE {
                    continue;
                }
                let mut wave = base_p;
                if cand != b' ' && cand != b'\n' {
                    let repeats = recent_dodecagrams
                        .iter()
                        .filter(|&&(past_bucket, past_b)| {
                            past_bucket == dodeca_bucket && past_b == cand
                        })
                        .count();
                    wave -= repeat_penalty * repeats as f32;
                }
                for ch in self.chaos.chains.iter() {
                    wave += ((ch.phase_angle + (step as f64) * 0.43 + (b as f64) * 0.09).cos()
                        as f32)
                        * 0.035;
                }
                waves[b] = wave;
                if wave > best_score {
                    best_score = wave;
                    best_b = cand;
                }
            }

            let mut chosen = if temperature > 0.0 {
                let u = self.chaos_uniform(step as u64, stream_hash);
                sample_from_waves(&waves, best_score, temperature, u)
            } else {
                best_b
            };
            if let Some(lambda) = self.plan_margin {
                if let Some((sp, pos)) = committed.as_mut() {
                    chosen = sp[*pos];
                    *pos += 1;
                    if *pos >= sp.len() {
                        committed = None;
                    }
                } else if self.memory.in_response_segment
                    && self.memory.answer_tok.partial().is_empty()
                    && !crate::plan::AnswerTokenizer::is_letter(prev_b)
                    && free_words >= self.plan_gap
                {
                    let margin = lambda * (max_p - mean_p).max(1e-3);
                    let m = &self.memory;
                    let targets: Vec<Vec<u8>> = (0..m.plan.len())
                        .filter(|&i| m.plan_consumed & (1 << i) == 0)
                        .take(2)
                        .map(|i| m.plan[i].word.bytes[..m.plan[i].word.len as usize].to_vec())
                        .collect();
                    for sp in targets {
                        let first = sp[0];
                        let upper = first.to_ascii_uppercase();
                        let (b, w) = if waves[upper as usize] > waves[first as usize] {
                            (upper, waves[upper as usize])
                        } else {
                            (first, waves[first as usize])
                        };
                        if w >= best_score - margin {
                            chosen = b;
                            free_words = 0;
                            if sp.len() > 1 {
                                committed = Some((sp, 1));
                            }
                            break;
                        }
                    }
                }
            }

            // NO-DROP LAW: the strongest candidate that was not emitted is absorbed.
            let mut runner_up_b = b' ';
            let mut runner_score = f32::NEG_INFINITY;
            for (b, &w) in waves.iter().enumerate() {
                if b as u8 != chosen && w > runner_score {
                    runner_score = w;
                    runner_up_b = b as u8;
                }
            }
            self.memory.absorb_discarded_byte(runner_up_b, 0.0015);

            if chosen == END_OF_SAMPLE && stop_at_end {
                reason = StopReason::EndByte;
                break;
            }
            let best_b = chosen;
            if crate::plan::AnswerTokenizer::is_letter(prev_b) && !crate::plan::AnswerTokenizer::is_letter(best_b) && committed.is_none() {
                free_words = free_words.saturating_add(1);
            }
            self.memory.update_delimiter_depth(best_b);
            self.memory.advance_generation_cursor(best_b);
            out_bytes.push(best_b);
            stream_hash = (stream_hash ^ best_b as u64).wrapping_mul(0x0000_0100_0000_01B3);
            recent_dodecagrams.push((dodeca_bucket, best_b));

            if stop_at_end && ends_with_protocol_marker(&out_bytes) {
                out_bytes.truncate(out_bytes.len() - 4);
                reason = StopReason::Marker;
                break;
            }

            let byte_hv = &self.memory.byte_basis[best_b as usize];
            let prev_hv = &self.memory.byte_basis[prev_b as usize];
            let digram_hv = prev_hv.bind_permuted(byte_hv, 1);
            probe_ngram = probe_ngram.bind_permuted(byte_hv, 3);
            probe_ngram.bundle_weighted(&digram_hv, 0.72, 0.28);

            let concept_ref = &self.memory.concept_nodes[(concept_seed + step) % NUM_CONCEPTS];
            for i in 0..HDC_DIM {
                let v = 0.58 * probe_state.data[i]
                    + 0.28 * probe_ngram.data[i]
                    + 0.08 * self.memory.global_inertial_field.data[i]
                    + 0.06 * concept_ref.data[i];
                probe_state.data[i] = v / (1.0 + v.abs() * 0.35);
            }
            probe_history.copy_within(1..HISTORY_LEN, 0);
            probe_history[HISTORY_LEN - 1] = best_b;
        }

        self.memory.conv_history = snapshot.conv_history;
        self.memory.brace_depth = snapshot.brace_depth;
        self.memory.paren_depth = snapshot.paren_depth;
        self.memory.bracket_depth = snapshot.bracket_depth;

        (out_bytes, reason)
    }

    /// Like [`Self::generate_bytes`], but at the start of each word of the answer `proposer`
    /// may return a whole word to write (byte by byte); otherwise the bytes are chosen as usual.
    /// `proposer(out_so_far, waves, best_wave, spread)`. Experiment `experimento-toks-arco`.
    pub fn generate_steered(
        &mut self,
        prompt_text: Option<&str>,
        max_len: usize,
        stop_at_end: bool,
        proposer: &mut dyn FnMut(&[u8], &[f32; BYTE_VOCAB], f32, f32) -> Option<Vec<u8>>,
    ) -> (Vec<u8>, StopReason) {
        let snapshot = GenerationSnapshot {
            conv_history: self.memory.conv_history,
            brace_depth: self.memory.brace_depth,
            paren_depth: self.memory.paren_depth,
            bracket_depth: self.memory.bracket_depth,
        };

        let mut prompt_anchor = self.memory.active_context.clone();
        if let Some(text) = prompt_text {
            let intent_hv = self.memory.encode_intent_hypervector(text);
            prompt_anchor.bundle_weighted(&intent_hv, 0.65, 0.35);
        }

        let mut out_bytes: Vec<u8> = Vec::with_capacity(max_len);
        let mut reason = StopReason::Length;
        let mut probe_history = self.memory.history;
        let mut probe_state = self.memory.active_context.clone();
        let mut probe_ngram = self.memory.ngram_trace.clone();
        let mut recent_dodecagrams: Vec<(usize, u8)> = Vec::with_capacity(max_len);
        let concept_seed = self.memory.history.iter().map(|&b| b as usize).sum::<usize>();
        let temperature = self.sample_temperature;
        let mut stream_hash = 0xCBF2_9CE4_8422_2325u64;
        let mut waves = [f32::NEG_INFINITY; BYTE_VOCAB];
        // Plan word being written (spelling, next position), with plan-aware decoding.
        let mut committed: Option<(Vec<u8>, usize)> = None;
        let mut close_word = false;
        // Words written since the last plan word (starts high: the first one can be a plan word).
        let mut free_words = usize::MAX / 2;

        for step in 0..max_len {
            let potentials =
                self.memory
                    .project_state_open_ended(&probe_state, &prompt_anchor, &probe_history);
            let dodeca_bucket =
                crate::context_tables::context_key(&probe_history, 0x0C00_0000_0000_000C) as usize;
            let prev_b = probe_history[HISTORY_LEN - 1];

            // Anti-loop penalty, relative to the scale of the potentials so it works whatever
            // the learned mixing weights are: half the gap between the best and the mean
            // candidate, once per earlier time this byte followed the same 12-byte context.
            let max_p = potentials.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
            let mean_p = potentials.iter().sum::<f32>() / BYTE_VOCAB as f32;
            let repeat_penalty = 0.5 * (max_p - mean_p).max(1e-3);

            let mut best_b = b' ';
            let mut best_score = f32::NEG_INFINITY;
            for (b, &base_p) in potentials.iter().enumerate() {
                let cand = b as u8;
                waves[b] = f32::NEG_INFINITY;
                // Printable ASCII, newline, UTF-8 bytes and the end-of-sample byte are allowed
                if cand < 0x20 && cand != b'\n' && cand != END_OF_SAMPLE {
                    continue;
                }
                let mut wave = base_p;
                if cand != b' ' && cand != b'\n' {
                    let repeats = recent_dodecagrams
                        .iter()
                        .filter(|&&(past_bucket, past_b)| {
                            past_bucket == dodeca_bucket && past_b == cand
                        })
                        .count();
                    wave -= repeat_penalty * repeats as f32;
                }
                for ch in self.chaos.chains.iter() {
                    wave += ((ch.phase_angle + (step as f64) * 0.43 + (b as f64) * 0.09).cos()
                        as f32)
                        * 0.035;
                }
                waves[b] = wave;
                if wave > best_score {
                    best_score = wave;
                    best_b = cand;
                }
            }

            let mut chosen = if temperature > 0.0 {
                let u = self.chaos_uniform(step as u64, stream_hash);
                sample_from_waves(&waves, best_score, temperature, u)
            } else {
                best_b
            };
            if let Some((sp, pos)) = committed.as_mut() {
                chosen = sp[*pos];
                *pos += 1;
                if *pos >= sp.len() {
                    committed = None;
                    close_word = crate::plan::AnswerTokenizer::is_letter(chosen);
                }
            } else if close_word {
                // Tras una palabra propuesta, la palabra termina aquí: el mejor byte que no sea letra.
                close_word = false;
                if crate::plan::AnswerTokenizer::is_letter(chosen) {
                    let mut bb = (b' ', f32::NEG_INFINITY);
                    for (k, &w) in waves.iter().enumerate() {
                        if !crate::plan::AnswerTokenizer::is_letter(k as u8) && w > bb.1 {
                            bb = (k as u8, w);
                        }
                    }
                    chosen = bb.0;
                }
            } else if self.memory.in_response_segment
                && self.memory.answer_tok.partial().is_empty()
                && !crate::plan::AnswerTokenizer::is_letter(prev_b)
            {
                if let Some(sp) = proposer(&out_bytes, &waves, best_score, (max_p - mean_p).max(1e-3)) {
                    if !sp.is_empty() {
                        chosen = sp[0];
                        if sp.len() > 1 {
                            committed = Some((sp, 1));
                        } else {
                            close_word = crate::plan::AnswerTokenizer::is_letter(chosen);
                        }
                    }
                }
            }

            // NO-DROP LAW: the strongest candidate that was not emitted is absorbed.
            let mut runner_up_b = b' ';
            let mut runner_score = f32::NEG_INFINITY;
            for (b, &w) in waves.iter().enumerate() {
                if b as u8 != chosen && w > runner_score {
                    runner_score = w;
                    runner_up_b = b as u8;
                }
            }
            self.memory.absorb_discarded_byte(runner_up_b, 0.0015);

            if chosen == END_OF_SAMPLE && stop_at_end {
                reason = StopReason::EndByte;
                break;
            }
            let best_b = chosen;
            if crate::plan::AnswerTokenizer::is_letter(prev_b) && !crate::plan::AnswerTokenizer::is_letter(best_b) && committed.is_none() {
                free_words = free_words.saturating_add(1);
            }
            self.memory.update_delimiter_depth(best_b);
            self.memory.advance_generation_cursor(best_b);
            out_bytes.push(best_b);
            stream_hash = (stream_hash ^ best_b as u64).wrapping_mul(0x0000_0100_0000_01B3);
            recent_dodecagrams.push((dodeca_bucket, best_b));

            if stop_at_end && ends_with_protocol_marker(&out_bytes) {
                out_bytes.truncate(out_bytes.len() - 4);
                reason = StopReason::Marker;
                break;
            }

            let byte_hv = &self.memory.byte_basis[best_b as usize];
            let prev_hv = &self.memory.byte_basis[prev_b as usize];
            let digram_hv = prev_hv.bind_permuted(byte_hv, 1);
            probe_ngram = probe_ngram.bind_permuted(byte_hv, 3);
            probe_ngram.bundle_weighted(&digram_hv, 0.72, 0.28);

            let concept_ref = &self.memory.concept_nodes[(concept_seed + step) % NUM_CONCEPTS];
            for i in 0..HDC_DIM {
                let v = 0.58 * probe_state.data[i]
                    + 0.28 * probe_ngram.data[i]
                    + 0.08 * self.memory.global_inertial_field.data[i]
                    + 0.06 * concept_ref.data[i];
                probe_state.data[i] = v / (1.0 + v.abs() * 0.35);
            }
            probe_history.copy_within(1..HISTORY_LEN, 0);
            probe_history[HISTORY_LEN - 1] = best_b;
        }

        self.memory.conv_history = snapshot.conv_history;
        self.memory.brace_depth = snapshot.brace_depth;
        self.memory.paren_depth = snapshot.paren_depth;
        self.memory.bracket_depth = snapshot.bracket_depth;

        (out_bytes, reason)
    }

    /// Uniform number in [0, 1) from the phases of the 10 chains, the step and the bytes
    /// generated so far (deterministic: same seed and prompt, same answer).
    fn chaos_uniform(&self, step: u64, stream_hash: u64) -> f64 {
        let mut z = stream_hash ^ step.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for ch in self.chaos.chains.iter() {
            z ^= ch.phase_angle.to_bits();
            z = splitmix64(z);
        }
        (z >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Answers a question: reads `P: <pregunta> R: ` and generates until the model ends the turn.
    pub fn answer(&mut self, question: &str, max_len: usize, show_details: bool) -> Result<String> {
        let question = crate::datasets::collapse_whitespace(question);
        let input = format!("P: {} R: ", question);
        let (surprise, sync, entropy, node) = self.read_input(&input);

        if show_details {
            let weights = self.memory.prompt_word_weights();
            println!(
                "  · palabras clave: {} de {} conocidas | sync {:.0}% | entropía {:.3} | sorpresa {:.3} | nodo #{}",
                weights.len(),
                self.memory.prompt_words.len(),
                sync * 100.0,
                entropy,
                surprise,
                node
            );
            if weights.is_empty() {
                println!("  · ninguna palabra de la pregunta apareció en el entrenamiento: responde solo con n-gramas");
            }
        }

        let response = self.generate(Some(&question), max_len, true);
        Ok(response.trim().to_string())
    }

    /// Continues a raw text (story, code...) without the `P:`/`R:` conversational protocol.
    pub fn continue_text(&mut self, text: &str, max_len: usize) -> String {
        self.read_input(text);
        self.generate(None, max_len, true)
    }

    /// Interactive REPL.
    pub fn run_chat(&mut self, max_len: usize, show_details: bool) -> Result<()> {
        println!("==========================================================================================");
        println!("  PROJECT-LOGOS :: CHAT (bytes aprendidos: {})", self.memory.total_steps_trained);
        println!("  Escribe una pregunta. '/continuar <texto>' continúa un texto sin formato pregunta/respuesta.");
        println!("  'salir' para terminar. Cada respuesta se genera byte a byte desde lo aprendido.");
        println!("==========================================================================================\n");

        let stdin = io::stdin();
        loop {
            print!("tú> ");
            io::stdout().flush()?;
            let mut line = String::new();
            if stdin.lock().read_line(&mut line)? == 0 {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if matches!(trimmed.to_lowercase().as_str(), "salir" | "exit" | "quit" | ":q") {
                break;
            }
            if let Some(rest) = trimmed.strip_prefix("/continuar ") {
                let out = self.continue_text(rest, max_len);
                println!("logos> {}{}\n", rest, out);
                continue;
            }
            let response = self.answer(trimmed, max_len, show_details)?;
            println!("logos> {}\n", response);
            compile_rust_block_if_present(&response);
        }
        Ok(())
    }
}

/// Position in the weighted round-robin over the datasets, and how many bytes each dataset
/// may still give in this session (`None` = no pass limit).
struct MixCursor {
    source: usize,
    taken: usize,
    budgets: Vec<Option<u64>>,
}

impl MixCursor {
    fn new(sources: &[WeightedSource]) -> Self {
        Self {
            source: 0,
            taken: 0,
            budgets: sources
                .iter()
                .map(|w| w.source.remaining_training_bytes())
                .collect(),
        }
    }

    /// `true` when dataset `i` already gave more than its share of the session so far.
    /// Spreading each dataset's allowed passes over the whole session keeps the mix the same
    /// from the first byte to the last; spending them early made small datasets disappear
    /// halfway, and the brain forgot them (measured: rust-explicado 2.8 -> 5.2 BPB).
    fn ahead_of_pace(&self, i: usize, source: &SampleSource, progress: f64) -> bool {
        let Some(budget) = self.budgets[i] else {
            return false;
        };
        let slack = (budget as f64 * 0.01).max(64.0 * 1024.0);
        source.session_bytes as f64 > progress * budget as f64 + slack
    }
}

/// " | quedan X MB repartidos en la sesión" for datasets with a pass limit.
fn pass_budget_note(source: &SampleSource) -> String {
    match source.remaining_training_bytes() {
        Some(b) => format!(" | quedan {:.1} MB, repartidos en la sesión", b as f64 / 1e6),
        None => String::new(),
    }
}

/// Next training sample of the mix: `weight` samples from each dataset in turn, skipping
/// datasets that used up their passes or are ahead of their pace. If every dataset is ahead
/// of its pace, the pace is ignored for this sample. `None` when every dataset is used up.
fn next_mixed_sample(
    sources: &mut [WeightedSource],
    cursor: &mut MixCursor,
    progress: f64,
) -> Result<Option<String>> {
    let n = sources.len();
    for paced in [true, false] {
        for _ in 0..2 * n + 2 {
            let i = cursor.source;
            let usable = cursor.taken < sources[i].weight.max(1)
                && !sources[i].source.exhausted()
                && !(paced && cursor.ahead_of_pace(i, &sources[i].source, progress));
            if usable {
                if let Some(sample) = sources[i].source.next_training_sample()? {
                    cursor.taken += 1;
                    return Ok(Some(sample));
                }
            }
            cursor.source = (i + 1) % n;
            cursor.taken = 0;
        }
    }
    Ok(None)
}

/// Ablation configurations: name and the components switched off.
const ABLATIONS: [(&str, &[usize]); 12] = [
    ("completo", &[]),
    ("sin hdc", &[0]),
    ("sin puente", &[8]),
    ("sin 12-48B", &[5, 6, 7]),
    ("sin pal2", &[11]),
    ("sin palP", &[12]),
    ("sin palabras", &[11, 12]),
    ("sin puente2", &[13]),
    ("sin objetivo", &[14]),
    ("sin fin", &[15]),
    ("sin plan", &[14, 15]),
    ("solo 1-4B", &[0, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15]),
];

/// Bytes per dataset used to fit the softmax temperature.
const CALIBRATION_BYTES_PER_SOURCE: usize = 3000;

struct EvalAcc {
    bytes: u64,
    swarm_hits: u64,
    constant_hits: u64,
    answer_bytes: u64,
    nll: Vec<f64>,
    answer_nll: Vec<f64>,
    argmax_hits: Vec<u64>,
    gzip_bits: f64,
}

impl EvalAcc {
    fn new(n: usize) -> Self {
        Self {
            bytes: 0,
            swarm_hits: 0,
            constant_hits: 0,
            answer_bytes: 0,
            nll: vec![0.0; n],
            answer_nll: vec![0.0; n],
            argmax_hits: vec![0; n],
            gzip_bits: 0.0,
        }
    }
    fn pct(&self, hits: u64) -> f64 {
        100.0 * hits as f64 / self.bytes.max(1) as f64
    }
    fn bpb(&self, k: usize) -> f64 {
        self.nll[k] / std::f64::consts::LN_2 / self.bytes.max(1) as f64
    }
    fn answer_bpb(&self, k: usize) -> f64 {
        self.answer_nll[k] / std::f64::consts::LN_2 / self.answer_bytes.max(1) as f64
    }
    fn add(&mut self, o: &EvalAcc) {
        self.bytes += o.bytes;
        self.swarm_hits += o.swarm_hits;
        self.constant_hits += o.constant_hits;
        self.answer_bytes += o.answer_bytes;
        self.gzip_bits += o.gzip_bits;
        for k in 0..self.nll.len() {
            self.nll[k] += o.nll[k];
            self.answer_nll[k] += o.answer_nll[k];
            self.argmax_hits[k] += o.argmax_hits[k];
        }
    }
}

/// Negative log-likelihood (nats) of `target` under softmax(potentials / temperature).
fn nll_at(potentials: &[f32; BYTE_VOCAB], target: u8, temperature: f64) -> f64 {
    let inv_t = 1.0 / temperature;
    let max = potentials.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v)) as f64;
    let sum: f64 = potentials
        .iter()
        .map(|&v| ((v as f64 - max) * inv_t).exp())
        .sum();
    sum.ln() - (potentials[target as usize] as f64 - max) * inv_t
}

/// Temperature minimizing the mean NLL on calibration data (golden-section search on log T).
fn fit_temperature(data: &[([f32; BYTE_VOCAB], u8)]) -> f64 {
    if data.is_empty() {
        return 1.0;
    }
    let loss = |log_t: f64| -> f64 {
        let t = log_t.exp();
        data.iter().map(|(p, y)| nll_at(p, *y, t)).sum::<f64>()
    };
    let (mut lo, mut hi) = ((0.01f64).ln(), (100.0f64).ln());
    let g = (5.0f64.sqrt() - 1.0) / 2.0;
    let mut x1 = hi - g * (hi - lo);
    let mut x2 = lo + g * (hi - lo);
    let (mut f1, mut f2) = (loss(x1), loss(x2));
    for _ in 0..40 {
        if f1 < f2 {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - g * (hi - lo);
            f1 = loss(x1);
        } else {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + g * (hi - lo);
            f2 = loss(x2);
        }
    }
    ((lo + hi) / 2.0).exp()
}

/// Size in bits of `data` compressed with raw deflate (gzip without headers) at maximum level.
fn deflate_bits(data: &[u8]) -> f64 {
    use flate2::{Compression, write::DeflateEncoder};
    let mut enc = DeflateEncoder::new(Vec::new(), Compression::best());
    if enc.write_all(data).is_err() {
        return f64::NAN;
    }
    enc.finish().map(|v| v.len() as f64 * 8.0).unwrap_or(f64::NAN)
}

/// Index of the largest value (first one on ties).
fn argmax(values: &[f32]) -> u8 {
    let mut best = 0usize;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best as u8
}

/// If a generated answer contains a fenced ```rust block, tries to compile it with `rustc`
/// and runs it only if it compiles. Files go to `generado/`.
pub fn compile_rust_block_if_present(response: &str) {
    let Some(start) = response.find("```rust") else {
        return;
    };
    let after = &response[start + 7..];
    let code = after.split("```").next().unwrap_or(after);
    if !code.contains("fn main") {
        return;
    }
    let dir = PathBuf::from("generado");
    if fs::create_dir_all(&dir).is_err() {
        return;
    }
    let src = dir.join("respuesta.rs");
    let exe = dir.join(if cfg!(windows) { "respuesta.exe" } else { "respuesta" });
    if fs::write(&src, code).is_err() {
        return;
    }
    match Command::new("rustc").arg(&src).arg("-o").arg(&exe).output() {
        Ok(out) if out.status.success() => {
            println!("  [rustc] el bloque Rust generado compila ({}). Salida al ejecutarlo:", src.display());
            if let Ok(run) = Command::new(&exe).output() {
                print!("{}", String::from_utf8_lossy(&run.stdout));
            }
        }
        Ok(out) => {
            let err = String::from_utf8_lossy(&out.stderr);
            let first = err.lines().find(|l| l.contains("error")).unwrap_or("error");
            println!("  [rustc] el bloque Rust generado no compila: {}", first.trim());
        }
        Err(_) => {}
    }
}

fn push_window(window: &mut Vec<u8>, b: u8, len: usize) {
    if window.len() >= len {
        window.remove(0);
    }
    window.push(b);
}

#[inline]
fn printable(b: u8) -> char {
    if (32..=126).contains(&b) {
        b as char
    } else if b == b'\n' {
        '⏎'
    } else if b == END_OF_SAMPLE {
        '¶'
    } else {
        '·'
    }
}

/// Renders bytes for the console: valid UTF-8 is kept, newlines and sample ends are made visible.
fn visible(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .chars()
        .map(|c| match c {
            '\n' => '⏎',
            '\u{3}' => '¶',
            c if c.is_control() => '·',
            c => c,
        })
        .collect()
}

/// Longest answer generated per held-out question in `evaluar`.
const GEN_EVAL_LEN: usize = 400;
/// Decodings compared in `evaluar`: 0 = greedy, otherwise a multiple of the fitted temperature.
/// At 1.0 the answers fill with rare bytes and broken UTF-8 (measured: 0.007 F1 vs 0.017
/// greedy), so it is not compared any more.
const GEN_EVAL_FACTORS: [f32; 2] = [0.0, 0.5];

/// True when `out` ends with a protocol marker that starts another turn: ` R: ` or ` P: `
/// (also after a newline).
fn ends_with_protocol_marker(out: &[u8]) -> bool {
    let n = out.len();
    n >= 4
        && (out[n - 3..] == *b"R: " || out[n - 3..] == *b"P: ")
        && (out[n - 4] == b' ' || out[n - 4] == b'\n')
}

/// Draws a byte with probability proportional to exp((wave - max) / temperature).
fn sample_from_waves(waves: &[f32; BYTE_VOCAB], max: f32, temperature: f32, u: f64) -> u8 {
    let mut weights = [0.0f64; BYTE_VOCAB];
    let mut total = 0.0f64;
    for (w, &v) in weights.iter_mut().zip(waves.iter()) {
        if v.is_finite() {
            *w = (((v - max) / temperature) as f64).exp();
            total += *w;
        }
    }
    let mut target = u * total;
    let mut last = 0u8;
    for (b, &w) in weights.iter().enumerate() {
        if w > 0.0 {
            last = b as u8;
            if target < w {
                return b as u8;
            }
            target -= w;
        }
    }
    last
}

fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Function words used only to measure generated answers in `evaluar` (language guess and
/// leaving them out of the content-word overlap). Generation never reads this list.
const EVAL_ES_WORDS: &[&str] = &[
    "el", "la", "los", "las", "de", "que", "y", "en", "un", "una", "es", "por", "para", "con",
    "se", "del", "al", "como", "más", "su", "lo", "sus", "pero", "este", "esta",
];
const EVAL_EN_WORDS: &[&str] = &[
    "the", "of", "and", "to", "in", "is", "that", "it", "for", "with", "as", "are", "on", "this",
    "be", "you", "was", "by", "or", "not", "can", "your", "have", "from", "an",
];

fn eval_words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_lowercase())
        .collect()
}

/// `Some(true)` = Spanish, `Some(false)` = English, `None` = cannot tell.
fn guess_spanish(words: &[String]) -> Option<bool> {
    let es = words.iter().filter(|w| EVAL_ES_WORDS.contains(&w.as_str())).count();
    let en = words.iter().filter(|w| EVAL_EN_WORDS.contains(&w.as_str())).count();
    if es == en { None } else { Some(es > en) }
}

fn content_words(words: &[String]) -> std::collections::HashSet<&str> {
    words
        .iter()
        .filter(|w| {
            w.chars().count() >= 4
                && !EVAL_ES_WORDS.contains(&w.as_str())
                && !EVAL_EN_WORDS.contains(&w.as_str())
        })
        .map(|w| w.as_str())
        .collect()
}

/// Measures of generated answers against the real held-out answers.
#[derive(Default)]
struct GenAcc {
    n: u64,
    end_byte: u64,
    marker: u64,
    length: u64,
    lang_n: u64,
    lang_ok: u64,
    f1_sum: f64,
    rep_sum: f64,
    len_sum: u64,
    /// Questions with a non-empty plan, and plan quality against the real answer's keywords.
    planned: u64,
    plan_len_sum: u64,
    plan_precision_sum: f64,
    plan_recall_sum: f64,
    recall_n: u64,
    /// Planned answers: share of the plan written, and endings with the plan used up.
    coverage_sum: f64,
    end_used_up: u64,
}

impl GenAcc {
    /// Plan of the question just read, against the keywords of the real answer (chosen as in
    /// training: the rarest content words by answer frequency).
    fn add_plan(&mut self, memory: &HdcMemory, reference: &str) {
        let n = memory.conversational_samples_seen;
        let words = crate::plan::AnswerTokenizer::words_of(reference.as_bytes());
        let truth: Vec<u32> = crate::plan::keywords(&words, |id| {
            crate::plan::answer_idf(memory.answer_df[HdcMemory::word_df_bucket(id as u64)], n)
        })
        .iter()
        .map(|w| w.id)
        .collect();
        if !memory.plan.is_empty() {
            self.planned += 1;
            self.plan_len_sum += memory.plan.len() as u64;
            let hits = memory.plan.iter().filter(|s| truth.contains(&s.word.id)).count();
            self.plan_precision_sum += hits as f64 / memory.plan.len() as f64;
        }
        if !truth.is_empty() {
            self.recall_n += 1;
            let hits = truth.iter().filter(|id| memory.plan.iter().any(|s| s.word.id == **id)).count();
            self.plan_recall_sum += hits as f64 / truth.len() as f64;
        }
    }

    /// After generating: how much of the plan was written, and whether the answer ended with
    /// the plan used up.
    fn add_coverage(&mut self, memory: &HdcMemory, reason: StopReason) {
        if memory.plan.is_empty() {
            return;
        }
        self.coverage_sum += memory.plan_consumed.count_ones() as f64 / memory.plan.len() as f64;
        if reason == StopReason::EndByte && memory.plan_used_up() {
            self.end_used_up += 1;
        }
    }

    fn add(&mut self, answer: &str, reference: &str, reason: StopReason) {
        self.n += 1;
        match reason {
            StopReason::EndByte => self.end_byte += 1,
            StopReason::Marker => self.marker += 1,
            StopReason::Length => self.length += 1,
        }
        self.len_sum += answer.len() as u64;
        let gen_words = eval_words(answer);
        let ref_words = eval_words(reference);
        if let Some(ref_es) = guess_spanish(&ref_words) {
            self.lang_n += 1;
            self.lang_ok += (guess_spanish(&gen_words) == Some(ref_es)) as u64;
        }
        let g = content_words(&gen_words);
        let r = content_words(&ref_words);
        let common = g.intersection(&r).count() as f64;
        if common > 0.0 {
            let p = common / g.len() as f64;
            let rc = common / r.len() as f64;
            self.f1_sum += 2.0 * p * rc / (p + rc);
        }
        if gen_words.len() >= 3 {
            let trigrams: Vec<&[String]> = gen_words.windows(3).collect();
            let mut seen = std::collections::HashSet::new();
            let repeated = trigrams.iter().filter(|t| !seen.insert(**t)).count();
            self.rep_sum += repeated as f64 / trigrams.len() as f64;
        }
    }
}
