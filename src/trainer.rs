//! # Module: `trainer`
//! Mirror-Cycle Language & Code Acquisition Pipeline (`Read <-> Write`), Vital Dynamics Engine
//! ($\mathcal{L}_{\text{fric}}, R_{\text{cur}}, R_{\text{sync}}$), streaming curriculum over the
//! datasets in `datasets.json`, held-out evaluation, and open-ended byte-by-byte generation.
//!
//! Every output is produced byte by byte from the learned tables and HDC projections; there are
//! no canned answers, templates, or intent classifiers anywhere in this module.

use crate::chaos_engine::{ChaosEngine, NUM_CHAINS};
use crate::datasets::{SampleSource, is_holdout};
use crate::hdc_memory::{END_OF_SAMPLE, HDC_DIM, HISTORY_LEN, HdcMemory, NUM_CONCEPTS};
use anyhow::Result;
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

/// One dataset in the training mix and how many samples it contributes per round.
pub struct WeightedSource {
    pub source: SampleSource,
    pub weight: usize,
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
}

/// Small piece of `HdcMemory` state that generation temporarily modifies.
struct GenerationSnapshot {
    conv_history: [u8; crate::hdc_memory::CONV_HISTORY_LEN],
    brace_depth: i32,
    paren_depth: i32,
    bracket_depth: i32,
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
        let pre_history = self.memory.history;
        let prev1 = self.memory.prev_byte;
        let pre_read_state = self.memory.active_context.clone();

        // 1. SWARM COLLAPSE (WRITE / BABBLE): 10 Chaotic Chains interfere to emit a byte
        let collapse = self.chaos.step_and_collapse(prev1, &mut self.memory);
        let emitted_byte = collapse.emitted_byte;

        // 2. MIRROR RE-READ CHECK: What internal state would our emitted byte produce?
        let hypothetical_state = self.memory.probe_hypothetical_read(prev1, emitted_byte);
        let syntax_penalty = self.memory.syntactic_dissonance_penalty(emitted_byte);

        // 3. ACTUAL READ PHASE: Perturb conceptual graph G with the real byte from the stream
        let (initial_surprise, compression_gain, _winning_concept) =
            self.memory.read_byte(target_byte);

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

        self.chaos
            .modulate_vital_forces(friction_loss, curiosity_reward, sync_reward);

        let hit = if emitted_byte == target_byte { 1.0 } else { 0.0 };
        self.ema_entropy = 0.98 * self.ema_entropy + 0.02 * collapse.branch_entropy;
        self.ema_curiosity = 0.98 * self.ema_curiosity + 0.02 * curiosity_reward;
        self.ema_friction = 0.98 * self.ema_friction + 0.02 * friction_loss;
        self.ema_sync = 0.98 * self.ema_sync + 0.02 * sync_reward;
        self.ema_accuracy = 0.99 * self.ema_accuracy + 0.01 * hit;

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
                "  · {:<20} peso {} | {} | reanuda en la muestra {}",
                ws.source.name, ws.weight, len, ws.source.consumed
            );
        }
        println!("==========================================================================================");

        'outer: loop {
            for si in 0..sources.len() {
                for _ in 0..sources[si].weight.max(1) {
                    if stop.load(Ordering::Relaxed) {
                        println!("\n[Ctrl+C] Deteniendo y guardando...");
                        break 'outer;
                    }
                    if limits.max_bytes.is_some_and(|m| session_bytes >= m)
                        || limits.max_duration.is_some_and(|d| start.elapsed() >= d)
                    {
                        break 'outer;
                    }

                    let sample = sources[si].source.next_training_sample()?;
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
            }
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
    pub fn evaluate(&mut self, sources: &mut [WeightedSource], samples_per_source: usize) -> Result<()> {
        self.memory.learning_enabled = false;
        println!("==========================================================================================");
        println!("  EVALUACIÓN con muestras reservadas (nunca vistas en entrenamiento)");
        println!("  modelo    = byte que emite el enjambre de 10 cadenas (lo mismo que al entrenar)");
        println!("  constante = predecir siempre el byte más frecuente (referencia mínima)");
        println!("  respuestas con/sin puente = acierto en los bytes de 'R: ...' con y sin el puente");
        println!("  por palabra (máximo de la proyección, sin caos), para ver si las palabras de la");
        println!("  pregunta ayudan a predecir la respuesta.");
        println!("==========================================================================================");

        let mut grand = EvalCounts::default();
        for ws in sources.iter_mut() {
            let mut counts = EvalCounts::default();
            let mut taken = 0usize;
            let mut scanned = 0u64;
            let scan_limit = (samples_per_source as u64 + 1) * crate::datasets::HOLDOUT_EVERY * 2;
            while taken < samples_per_source && scanned < scan_limit {
                let (ord, sample) = ws.source.next_sample()?;
                scanned += 1;
                if !is_holdout(ord) {
                    continue;
                }
                taken += 1;
                self.evaluate_sample(&sample, &mut counts);
            }
            let answers = if counts.answer_bytes > 0 {
                format!(
                    " | respuestas: con puente {:>5.1}% / sin puente {:>5.1}%",
                    counts.answer_pct(counts.answer_bridge_hits),
                    counts.answer_pct(counts.answer_no_bridge_hits)
                )
            } else {
                String::new()
            };
            println!(
                "  {:<18} {:>4} muestras {:>8} bytes | modelo {:>5.1}% | constante {:>5.1}%{}",
                ws.source.name,
                taken,
                counts.bytes,
                counts.pct(counts.model_hits),
                counts.pct(counts.constant_hits),
                answers
            );
            grand.add(&counts);
        }
        println!("------------------------------------------------------------------------------------------");
        println!(
            "  TOTAL {} bytes | modelo {:.1}% | constante {:.1}% | respuestas: con puente {:.1}% / sin puente {:.1}%",
            grand.bytes,
            grand.pct(grand.model_hits),
            grand.pct(grand.constant_hits),
            grand.answer_pct(grand.answer_bridge_hits),
            grand.answer_pct(grand.answer_no_bridge_hits)
        );
        Ok(())
    }

    fn evaluate_sample(&mut self, sample: &str, counts: &mut EvalCounts) {
        let constant_byte = argmax(&self.memory.empirical_byte_dist);
        self.memory.reset_stream_state();
        self.memory.read_byte(END_OF_SAMPLE);
        for target in sample.bytes() {
            let prev = self.memory.prev_byte;
            let prev2 = self.memory.prev2_byte;
            let in_answer = self.memory.in_response_segment;

            if in_answer {
                let with_bridge = argmax(&self.memory.project_state_to_byte_potentials(
                    &self.memory.active_context,
                    prev2,
                    prev,
                ));
                // The bridge is only consulted inside an answer: hide that flag to switch it off.
                self.memory.in_response_segment = false;
                let without_bridge = argmax(&self.memory.project_state_to_byte_potentials(
                    &self.memory.active_context,
                    prev2,
                    prev,
                ));
                self.memory.in_response_segment = true;
                counts.answer_bytes += 1;
                counts.answer_bridge_hits += (with_bridge == target) as u64;
                counts.answer_no_bridge_hits += (without_bridge == target) as u64;
            }

            let predicted = self.chaos.step_and_collapse(prev, &mut self.memory).emitted_byte;
            counts.bytes += 1;
            counts.model_hits += (predicted == target) as u64;
            counts.constant_hits += (constant_byte == target) as u64;
            self.memory.read_byte(target);
        }
    }

    // -----------------------------------------------------------------------------------------
    // Generation
    // -----------------------------------------------------------------------------------------

    /// Reads `input` (prefixed by an end-of-sample byte, exactly as samples look during
    /// training) through the swarm + HDC memory without learning from it.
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
        let mut probe_history = self.memory.history;
        let mut probe_state = self.memory.active_context.clone();
        let mut probe_ngram = self.memory.ngram_trace.clone();
        let mut recent_dodecagrams: Vec<(usize, u8)> = Vec::with_capacity(max_len);
        let concept_seed = self.memory.history.iter().map(|&b| b as usize).sum::<usize>();

        for step in 0..max_len {
            let potentials =
                self.memory
                    .project_state_open_ended(&probe_state, &prompt_anchor, &probe_history);
            let dodeca_bucket = HdcMemory::dodeca_bucket(&probe_history);
            let prev_b = probe_history[HISTORY_LEN - 1];

            let mut best_b = b' ';
            let mut runner_up_b = b' ';
            let mut best_score = f32::NEG_INFINITY;
            let mut second_score = f32::NEG_INFINITY;

            for (b, &base_p) in potentials.iter().enumerate() {
                let cand = b as u8;
                // Printable ASCII, newline, UTF-8 bytes and the end-of-sample byte are allowed
                if cand < 0x20 && cand != b'\n' && cand != END_OF_SAMPLE {
                    continue;
                }
                let mut wave = base_p;
                // Anti-loop: discourage repeating the same byte in the same 12-byte context
                if cand != b' ' && cand != b'\n' {
                    for &(past_bucket, past_b) in &recent_dodecagrams {
                        if past_bucket == dodeca_bucket && past_b == cand {
                            wave -= 3.5;
                        }
                    }
                }
                for ch in self.chaos.chains.iter() {
                    wave += ((ch.phase_angle + (step as f64) * 0.43 + (b as f64) * 0.09).cos()
                        as f32)
                        * 0.035;
                }
                if wave > best_score {
                    second_score = best_score;
                    runner_up_b = best_b;
                    best_score = wave;
                    best_b = cand;
                } else if wave > second_score {
                    second_score = wave;
                    runner_up_b = cand;
                }
            }

            // NO-DROP LAW: the runner-up trajectory is absorbed, never discarded.
            self.memory.absorb_discarded_byte(runner_up_b, 0.0015);

            if best_b == END_OF_SAMPLE && stop_at_end {
                break;
            }
            self.memory.update_delimiter_depth(best_b);
            self.memory.advance_generation_cursor(best_b);
            out_bytes.push(best_b);
            recent_dodecagrams.push((dodeca_bucket, best_b));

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

        String::from_utf8_lossy(&out_bytes).into_owned()
    }

    /// Answers a question: reads `P: <pregunta> R: ` and generates until the model ends the turn.
    pub fn answer(&mut self, question: &str, show_details: bool) -> Result<String> {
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

        let response = self.generate(Some(&question), 1500, true);
        Ok(response.trim().to_string())
    }

    /// Continues a raw text (story, code...) without the `P:`/`R:` conversational protocol.
    pub fn continue_text(&mut self, text: &str, max_len: usize) -> String {
        self.read_input(text);
        self.generate(None, max_len, true)
    }

    /// Interactive REPL.
    pub fn run_chat(&mut self, show_details: bool) -> Result<()> {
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
                let out = self.continue_text(rest, 400);
                println!("logos> {}{}\n", rest, out);
                continue;
            }
            let response = self.answer(trimmed, show_details)?;
            println!("logos> {}\n", response);
            compile_rust_block_if_present(&response);
        }
        Ok(())
    }
}

#[derive(Default)]
struct EvalCounts {
    bytes: u64,
    model_hits: u64,
    constant_hits: u64,
    answer_bytes: u64,
    answer_bridge_hits: u64,
    answer_no_bridge_hits: u64,
}

impl EvalCounts {
    fn pct(&self, hits: u64) -> f64 {
        100.0 * hits as f64 / self.bytes.max(1) as f64
    }
    fn answer_pct(&self, hits: u64) -> f64 {
        100.0 * hits as f64 / self.answer_bytes.max(1) as f64
    }
    fn add(&mut self, o: &EvalCounts) {
        self.bytes += o.bytes;
        self.model_hits += o.model_hits;
        self.constant_hits += o.constant_hits;
        self.answer_bytes += o.answer_bytes;
        self.answer_bridge_hits += o.answer_bridge_hits;
        self.answer_no_bridge_hits += o.answer_no_bridge_hits;
    }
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
