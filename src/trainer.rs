//! # Module: `trainer`
//! Mirror-Cycle Language & Code Acquisition Pipeline (`Read <-> Write`), Vital Dynamics Engine
//! ($\mathcal{L}_{\text{fric}}, R_{\text{cur}}, R_{\text{sync}}$), Multi-Dataset Hugging Face Hub
//! Curriculum Streamer, Compiler-in-the-Loop Snake Program Synthesis, and Live Telemetry.

use crate::chaos_engine::{ChaosEngine, NUM_CHAINS};
use crate::conversation_corpus::CONVERSATIONAL_FOUNDATION_PAIRS;
use crate::hdc_memory::{CONV_HISTORY_LEN, HISTORY_LEN, HdcMemory, MACRO_HISTORY_LEN};
use crate::snake_corpus::FULL_SNAKE_PROGRAM;
use anyhow::Result;
use crossbeam::channel::{Receiver, bounded};
use hf_hub::{Repo, RepoType, api::sync::Api};
use serde::Deserialize;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::Instant;

/// Flexible JSONL record supporting TinyStories, HumanEval-Rust (`diversoailab/humaneval-rust`),
/// and C-Rust Parallel Corpus (`hejlevoj/C-Rust-parallel-corpus`).
#[derive(Deserialize)]
struct FlexibleJsonlRecord {
    text: Option<String>,
    story: Option<String>,
    prompt: Option<String>,
    declaration: Option<String>,
    cannonical_solution: Option<String>,
    canonical_solution: Option<String>,
    rust_code: Option<String>,
    code: Option<String>,
    instruction: Option<String>,
    input: Option<String>,
    output: Option<String>,
}

#[derive(Deserialize)]
struct ShareGptTurn {
    from: Option<String>,
    value: Option<String>,
}

/// JSON array item supporting `bertin-project/alpaca-spanish`, `FreedomIntelligence/alpaca-gpt4-spanish`,
/// `FreedomIntelligence/evol-instruct-spanish`, `h2oai/openassistant_oasst1`, and `Ak1104/Rust_Code_Explanation`.
#[derive(Deserialize)]
struct FlexibleConversationalJsonRecord {
    instruction: Option<String>,
    input: Option<String>,
    output: Option<String>,
    conversations: Option<Vec<ShareGptTurn>>,
}

/// Curriculum mode for Project-Logos.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CurriculumMode {
    /// Interleaves Spanish/English Conversations (`alpaca-spanish`, `oasst1`) + Explained Rust Code + `TinyStories`.
    HybridLanguageAndCode,
    /// Pure Rust code & docstrings from Hugging Face Hub.
    RustCodeOnly,
    /// Pure Natural Language stories (`roneneldan/TinyStories`).
    NaturalLanguageOnly,
    /// Specialized Full-Program Synthesis Curriculum: Rust Terminal Snake Game + Compiler-in-the-Loop verification.
    SnakeProgram,
    /// High-Bit Conversational + Executable Code Curriculum (`bertin-project/alpaca-spanish` + `alpaca-gpt4-spanish` + Rust).
    ConversationalAndCode,
}

/// Configuration for the `LogosTrainer` streaming pipeline.
#[derive(Clone, Debug)]
pub struct TrainerConfig {
    /// Primary Hugging Face dataset repository ID.
    pub hf_dataset_repo: String,
    /// Primary filename inside the HF dataset repo.
    pub hf_filename: String,
    /// Active curriculum mode.
    pub curriculum: CurriculumMode,
    /// Optional local text or JSONL file path (overrides HF download if provided).
    pub local_file: Option<PathBuf>,
    /// Whether to fetch datasets from Hugging Face Hub (`true` by default).
    pub try_hf_hub: bool,
    /// Number of bytes to process per console telemetry frame.
    pub telemetry_interval: usize,
    /// Number of bytes between automatic binary checkpoints to disk.
    pub checkpoint_interval: usize,
    /// Path where the persistent brain checkpoint is stored.
    pub checkpoint_path: PathBuf,
    /// Path where the evolutionary progress log is appended.
    pub progress_log_path: PathBuf,
    /// If true, ignores any existing checkpoint on disk and starts a fresh model.
    pub reset_checkpoint: bool,
    /// Optional prompt for raw prefix completion (`--prompt "..."`).
    pub custom_prompt: Option<String>,
    /// Optional natural language instruction (`--ask "haz un juego de snake"`).
    pub ask_query: Option<String>,
    /// If true, launches the interactive LLM-like Assistant REPL (`--chat`).
    pub interactive_chat: bool,
    /// If true, immediately synthesizes `generated_snake.rs`, compiles it with `rustc`, and runs it.
    pub write_snake_now: bool,
    /// Total training steps (bytes) to run in this session (`0` = infinite continuous stream).
    pub max_steps: usize,
    /// Length of the rolling window for displaying emergent writing / babbling.
    pub window_len: usize,
}

impl Default for TrainerConfig {
    fn default() -> Self {
        Self {
            hf_dataset_repo: "diversoailab/humaneval-rust".to_string(),
            hf_filename: "humaneval_rust.jsonl".to_string(),
            curriculum: CurriculumMode::HybridLanguageAndCode,
            local_file: None,
            try_hf_hub: true,
            telemetry_interval: 5_000,
            checkpoint_interval: 25_000,
            checkpoint_path: PathBuf::from("checkpoints/logos_brain.bin"),
            progress_log_path: PathBuf::from("checkpoints/logos_progress.log"),
            reset_checkpoint: false,
            custom_prompt: None,
            ask_query: None,
            interactive_chat: false,
            write_snake_now: false,
            max_steps: 0,
            window_len: 64,
        }
    }
}

/// Snapshot of the Vital Dynamics forces and system telemetry at a given step.
#[derive(Clone, Debug)]
pub struct VitalTelemetry {
    pub session_step: usize,
    pub lifetime_steps: u64,
    pub bytes_per_sec: f64,
    /// Shannon entropy across the 10 chaotic branches ($H_{\text{swarm}}$).
    pub branch_entropy: f32,
    /// Epistemic Curiosity Reward ($R_{\text{cur}}$).
    pub curiosity_reward: f32,
    /// Dissonance Friction Punishment ($\mathcal{L}_{\text{fric}}$).
    pub friction_punishment: f32,
    /// Comprehension & Speech Synchronization Reward ($R_{\text{sync}}$).
    pub sync_reward: f32,
    /// Rolling byte reconstruction accuracy (Mirror convergence).
    pub mirror_accuracy: f32,
    /// Energy norm of the `No-Drop` global inertial field ($M_{\text{global}}$).
    pub inertial_tension_norm: f32,
    /// `candle-core` Tensor Concept Resonance energy on Device.
    pub device_concept_energy: f32,
    /// Total rejected trajectories preserved in the `No-Drop` field.
    pub absorbed_ghost_states: u64,
    /// Recent input text read from the stream ($X$).
    pub recent_read_text: String,
    /// Recent text written/babbled by the 10-chain mirror cycle ($\hat{X}$).
    pub recent_written_text: String,
    /// Autonomous Natural Language utterance babbled from internal state excitation.
    pub autonomous_lang_babble: String,
    /// Autonomous Rust Code utterance babbled when seeded with `fn `.
    pub autonomous_code_babble: String,
    /// Individual byte candidates across the 10 chains.
    pub chain_candidates: [u8; NUM_CHAINS],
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

impl LogosTrainer {
    pub fn new(config: TrainerConfig, mut memory: HdcMemory, chaos: ChaosEngine) -> Self {
        if !config.reset_checkpoint && config.checkpoint_path.exists() {
            match memory.load_checkpoint(&config.checkpoint_path) {
                Ok(()) => {
                    println!(
                        "[Checkpoint] Loaded existing Logos brain from '{}' (Lifetime Steps: {} | Ghost States: {})",
                        config.checkpoint_path.display(),
                        memory.total_steps_trained,
                        memory.absorbed_ghost_states
                    );
                }
                Err(e) => {
                    println!(
                        "[Checkpoint] Starting fresh brain (could not load {:?}: {})",
                        config.checkpoint_path, e
                    );
                }
            }
        } else {
            println!(
                "[Checkpoint] Initialized fresh Logos brain (will save to '{}')",
                config.checkpoint_path.display()
            );
        }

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

    /// Extracts clean natural language + Rust code training samples from a local cached file.
    fn load_samples_from_path(path: &Path, max_records: usize) -> Vec<String> {
        let mut samples = Vec::new();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase();

        if ext == "json" {
            let is_rust_explain = path
                .file_name()
                .and_then(|n| n.to_str())
                .map(|s| s.contains("Code_explanation"))
                .unwrap_or(false);

            if let Ok(raw) = fs::read_to_string(path) {
                if let Ok(records) =
                    serde_json::from_str::<Vec<FlexibleConversationalJsonRecord>>(&raw)
                {
                    for rec in records.into_iter().take(max_records) {
                        // 1. ShareGPT format (`FreedomIntelligence/alpaca-gpt4-spanish`, `evol-instruct-spanish`)
                        if let Some(convs) = rec.conversations {
                            let mut last_human: Option<String> = None;
                            for turn in convs {
                                let role = turn.from.unwrap_or_default().to_lowercase();
                                let val = collapse_whitespace(&turn.value.unwrap_or_default());
                                if val.is_empty() {
                                    continue;
                                }
                                if role == "human" || role == "user" {
                                    last_human = Some(val);
                                } else if (role == "gpt" || role == "assistant" || role == "bot")
                                    && last_human.is_some()
                                {
                                    let q = last_human.take().unwrap();
                                    if q.len() <= 180 && val.len() <= 450 {
                                        samples.push(format!("P: {} R: {}\n", q.trim(), val.trim()));
                                    }
                                }
                            }
                            continue;
                        }

                        let instr = collapse_whitespace(&rec.instruction.unwrap_or_default());
                        let inp = rec.input.unwrap_or_default();
                        let out = collapse_whitespace(&rec.output.unwrap_or_default());

                        // 2. OpenAssistant `<human>: ... <bot>: ...` format (`h2oai/openassistant_oasst1`)
                        if instr.is_empty() && out.is_empty() && inp.contains("<bot>:") {
                            if let Some((h_part, b_part)) = inp.split_once("<bot>:") {
                                let q = collapse_whitespace(
                                    h_part.trim_start_matches("<human>:").trim(),
                                );
                                let a = collapse_whitespace(
                                    b_part.split("<human>:").next().unwrap_or("").trim(),
                                );
                                if !q.is_empty() && !a.is_empty() && q.len() <= 180 && a.len() <= 450
                                {
                                    samples.push(format!("P: {} R: {}\n", q, a));
                                }
                            }
                            continue;
                        }

                        // 3. Alpaca / Rust Explanation format (`bertin-project/alpaca-spanish`, `Ak1104/Rust_Code_Explanation`)
                        let inp_clean = collapse_whitespace(&inp);
                        if is_rust_explain && !inp_clean.is_empty() {
                            samples.push(format!(
                                "P: {} - {} R: `{}`\n",
                                instr.trim(),
                                out.trim(),
                                inp_clean.trim()
                            ));
                        } else if !instr.is_empty() && !out.is_empty() {
                            if inp_clean.is_empty() {
                                if instr.len() <= 180 && out.len() <= 450 {
                                    samples.push(format!(
                                        "P: {} R: {}\n",
                                        instr.trim(),
                                        out.trim()
                                    ));
                                }
                            } else if instr.len() + inp_clean.len() <= 180 && out.len() <= 450 {
                                samples.push(format!(
                                    "P: {} ({}) R: {}\n",
                                    instr.trim(),
                                    inp_clean.trim(),
                                    out.trim()
                                ));
                            }
                        }
                    }
                    return samples;
                }
            }
        }

        if let Ok(file) = File::open(path) {
            let reader = BufReader::with_capacity(128 * 1024, file);
            for line_res in reader.lines() {
                if samples.len() >= max_records {
                    break;
                }
                if let Ok(line) = line_res {
                    let trimmed = line.trim();
                    if trimmed.is_empty() || trimmed == "<|endoftext|>" {
                        continue;
                    }
                    if trimmed.starts_with('{') {
                        if let Ok(rec) = serde_json::from_str::<FlexibleJsonlRecord>(trimmed) {
                            if let (Some(decl), Some(sol)) = (
                                rec.declaration,
                                rec.cannonical_solution.or(rec.canonical_solution),
                            ) {
                                let doc = rec
                                    .prompt
                                    .unwrap_or_default()
                                    .replace("/*", "// ")
                                    .replace("*\\", "")
                                    .replace("*/", "");
                                let clean_decl = strip_heavy_imports(&decl);
                                let formatted =
                                    format!("{} {}{}\n", doc.trim(), clean_decl.trim(), sol);
                                samples.push(collapse_whitespace(&formatted));
                                continue;
                            }
                            if let Some(rust_code) = rec.rust_code.or(rec.code) {
                                samples.push(collapse_whitespace(&rust_code));
                                continue;
                            }
                            if let (Some(inp), Some(out)) = (rec.input, rec.output) {
                                let instr = rec.instruction.unwrap_or_default();
                                let formatted =
                                    format!("// {} {}\n{}\n", instr.trim(), out.trim(), inp.trim());
                                samples.push(collapse_whitespace(&formatted));
                                continue;
                            }
                            if let Some(txt) = rec.text.or(rec.story) {
                                samples.push(collapse_whitespace(&txt));
                                continue;
                            }
                        }
                    } else {
                        samples.push(format!("{} ", collapse_whitespace(trimmed)));
                    }
                }
            }
        }

        samples
    }

    /// Spawns a bounded lock-free background producer thread (`crossbeam::channel::bounded`)
    /// that fetches and interleaves Hugging Face Hub datasets (`hf-hub`) or the Snake Program Curriculum.
    pub fn spawn_byte_stream(&self) -> Receiver<Vec<u8>> {
        let (tx, rx) = bounded::<Vec<u8>>(64);
        let cfg = self.config.clone();

        thread::spawn(move || {
            if cfg.curriculum == CurriculumMode::SnakeProgram {
                println!(
                    "[Snake-Curriculum] Streaming complete Rust Terminal Snake program ({} bytes/pass) with Compiler-in-the-Loop verification...",
                    FULL_SNAKE_PROGRAM.len()
                );
                loop {
                    if tx.send(FULL_SNAKE_PROGRAM.as_bytes().to_vec()).is_err() {
                        return;
                    }
                }
            }

            let mut curriculum_pool: Vec<String> = Vec::new();

            if let Some(ref local_path) = cfg.local_file {
                println!(
                    "[HF-Stream] Loading local dataset from '{}'...",
                    local_path.display()
                );
                curriculum_pool.extend(Self::load_samples_from_path(local_path, 25_000));
            } else if cfg.try_hf_hub {
                if let Ok(api) = Api::new() {
                    match cfg.curriculum {
                        CurriculumMode::HybridLanguageAndCode
                        | CurriculumMode::ConversationalAndCode => {
                            println!(
                                "[HF-Hub] [1/5] Syncing 'bertin-project/alpaca-spanish' (alpaca_data_cleaned_spanish.json)..."
                            );
                            let repo_es1 = api.repo(Repo::new(
                                "bertin-project/alpaca-spanish".to_string(),
                                RepoType::Dataset,
                            ));
                            let alpaca_es =
                                if let Ok(p) = repo_es1.get("alpaca_data_cleaned_spanish.json") {
                                    let s = Self::load_samples_from_path(&p, 2_500);
                                    println!(
                                        "  └─ Ready: {} Spanish Q&A pairs from alpaca-spanish.",
                                        s.len()
                                    );
                                    s
                                } else {
                                    Vec::new()
                                };

                            println!(
                                "[HF-Hub] [2/5] Syncing 'FreedomIntelligence/alpaca-gpt4-spanish' (alpaca-gpt4-spanish.json)..."
                            );
                            let repo_es2 = api.repo(Repo::new(
                                "FreedomIntelligence/alpaca-gpt4-spanish".to_string(),
                                RepoType::Dataset,
                            ));
                            let gpt4_es = if let Ok(p) = repo_es2.get("alpaca-gpt4-spanish.json") {
                                let s = Self::load_samples_from_path(&p, 2_000);
                                println!(
                                    "  └─ Ready: {} Spanish conversational dialogues from alpaca-gpt4-spanish.",
                                    s.len()
                                );
                                s
                            } else {
                                Vec::new()
                            };

                            println!(
                                "[HF-Hub] [3/5] Syncing 'h2oai/openassistant_oasst1' (openassistant_oasst1.json)..."
                            );
                            let repo_oa = api.repo(Repo::new(
                                "h2oai/openassistant_oasst1".to_string(),
                                RepoType::Dataset,
                            ));
                            let oasst_samples =
                                if let Ok(p) = repo_oa.get("openassistant_oasst1.json") {
                                    let s = Self::load_samples_from_path(&p, 1_500);
                                    println!(
                                        "  └─ Ready: {} OpenAssistant human-bot dialogues.",
                                        s.len()
                                    );
                                    s
                                } else {
                                    Vec::new()
                                };

                            println!(
                                "[HF-Hub] [4/5] Syncing 'Ak1104/Rust_Code_Explanation' (Code_explanation_dataset.json)..."
                            );
                            let repo1 = api.repo(Repo::new(
                                "Ak1104/Rust_Code_Explanation".to_string(),
                                RepoType::Dataset,
                            ));
                            let explain_samples =
                                if let Ok(p) = repo1.get("Code_explanation_dataset.json") {
                                    let s = Self::load_samples_from_path(&p, 1_500);
                                    println!(
                                        "  └─ Ready: {} Rust+Explanation conversational pairs.",
                                        s.len()
                                    );
                                    s
                                } else {
                                    Vec::new()
                                };

                            println!(
                                "[HF-Hub] [5/5] Syncing 'diversoailab/humaneval-rust' (humaneval_rust.jsonl)..."
                            );
                            let repo2 = api.repo(Repo::new(
                                "diversoailab/humaneval-rust".to_string(),
                                RepoType::Dataset,
                            ));
                            let humaneval_samples = if let Ok(p) = repo2.get("humaneval_rust.jsonl")
                            {
                                let s = Self::load_samples_from_path(&p, 1_000);
                                println!("  └─ Ready: {} idiomatic Rust functions.", s.len());
                                s
                            } else {
                                Vec::new()
                            };

                            let max_len = alpaca_es
                                .len()
                                .max(gpt4_es.len())
                                .max(oasst_samples.len())
                                .max(explain_samples.len())
                                .max(humaneval_samples.len())
                                .max(CONVERSATIONAL_FOUNDATION_PAIRS.len());

                            for i in 0..max_len {
                                // Anchor with high-density conversational & Rust synthesis pairs
                                curriculum_pool.push(
                                    CONVERSATIONAL_FOUNDATION_PAIRS
                                        [i % CONVERSATIONAL_FOUNDATION_PAIRS.len()]
                                    .to_string(),
                                );
                                if !alpaca_es.is_empty() {
                                    curriculum_pool.push(alpaca_es[i % alpaca_es.len()].clone());
                                }
                                if !gpt4_es.is_empty() {
                                    curriculum_pool.push(gpt4_es[i % gpt4_es.len()].clone());
                                }
                                if !oasst_samples.is_empty() {
                                    curriculum_pool
                                        .push(oasst_samples[i % oasst_samples.len()].clone());
                                }
                                if !explain_samples.is_empty() {
                                    curriculum_pool
                                        .push(explain_samples[i % explain_samples.len()].clone());
                                }
                                if !humaneval_samples.is_empty() {
                                    curriculum_pool.push(
                                        humaneval_samples[i % humaneval_samples.len()].clone(),
                                    );
                                }
                            }
                        }
                        CurriculumMode::RustCodeOnly => {
                            println!(
                                "[HF-Hub] Syncing '{}' ({})...",
                                cfg.hf_dataset_repo, cfg.hf_filename
                            );
                            let repo =
                                api.repo(Repo::new(cfg.hf_dataset_repo.clone(), RepoType::Dataset));
                            if let Ok(p) = repo.get(&cfg.hf_filename) {
                                let s = Self::load_samples_from_path(&p, 10_000);
                                println!("  └─ Ready: {} Rust records from HF Hub.", s.len());
                                curriculum_pool.extend(s);
                            }
                        }
                        CurriculumMode::NaturalLanguageOnly => {
                            println!(
                                "[HF-Hub] Syncing 'roneneldan/TinyStories' (TinyStories-valid.txt)..."
                            );
                            let repo = api.repo(Repo::new(
                                "roneneldan/TinyStories".to_string(),
                                RepoType::Dataset,
                            ));
                            if let Ok(p) = repo.get("TinyStories-valid.txt") {
                                let s = Self::load_samples_from_path(&p, 20_000);
                                println!("  └─ Ready: {} TinyStories lines from HF Hub.", s.len());
                                curriculum_pool.extend(s);
                            }
                        }
                        CurriculumMode::SnakeProgram => {
                            unreachable!()
                        }
                    }
                }
            }

            if curriculum_pool.is_empty() {
                for story in EMBEDDED_TINY_STORIES {
                    curriculum_pool.push((*story).to_string());
                }
                for code in EMBEDDED_RUST_SAMPLES {
                    curriculum_pool.push((*code).to_string());
                }
            }

            let pool_len = curriculum_pool.len().max(1);
            let mut epoch = 0usize;
            loop {
                let stride = (epoch * 7 + 1) % pool_len;
                for i in 0..pool_len {
                    let idx = (i.wrapping_mul(stride.max(1)) + epoch) % pool_len;
                    if tx.send(curriculum_pool[idx].as_bytes().to_vec()).is_err() {
                        return;
                    }
                }
                epoch = epoch.wrapping_add(1);
            }
        });

        rx
    }

    /// Executes a single **Mirror Cycle (`Read <-> Write`)** step on incoming byte `target_byte`.
    pub fn step_mirror_cycle(&mut self, target_byte: u8) -> (u8, [u8; NUM_CHAINS]) {
        let pre_history = self.memory.history;
        let pre_macro_history = self.memory.macro_history;
        let pre_cursor = self.memory.program_cursor;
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

        // 5. LOCAL PLASTIC UPDATE across all 6 horizons (1B, 2B, 4B, 7B, 12B, 24B+Cursor)
        self.memory.apply_local_plasticity_full(
            &pre_history,
            &pre_macro_history,
            pre_cursor,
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

    /// Generates an autonomous multi-byte sequence seeded with `seed_prefix` using pure
    /// open-ended HDC + multi-scale associative potentials (zero positional `cursor` lookup).
    pub fn generate_seeded_babble(&self, seed_prefix: &[u8], length: usize) -> String {
        let mut out_bytes = Vec::with_capacity(seed_prefix.len() + length);
        out_bytes.extend_from_slice(seed_prefix);

        let mut probe_history = [b' '; HISTORY_LEN];
        let mut probe_state = self.memory.active_context.clone();
        let mut probe_ngram = self.memory.ngram_trace.clone();

        for &b in seed_prefix {
            let p1 = probe_history[HISTORY_LEN - 1];
            let byte_hv = &self.memory.byte_basis[b as usize];
            let prev_hv = &self.memory.byte_basis[p1 as usize];
            let digram_hv = prev_hv.bind_permuted(byte_hv, 1);
            probe_ngram = probe_ngram.bind_permuted(byte_hv, 3);
            probe_ngram.bundle_weighted(&digram_hv, 0.72, 0.28);
            for i in 0..crate::hdc_memory::HDC_DIM {
                let v = 0.62 * probe_state.data[i]
                    + 0.28 * probe_ngram.data[i]
                    + 0.10 * self.memory.global_inertial_field.data[i];
                probe_state.data[i] = v / (1.0 + v.abs() * 0.35);
            }
            probe_history.copy_within(1..HISTORY_LEN, 0);
            probe_history[HISTORY_LEN - 1] = b;
        }

        let prompt_anchor = probe_state.clone();
        let mut recent_dodecagrams: Vec<(usize, u8)> = Vec::with_capacity(length);

        for step in 0..length {
            let potentials = self.memory.project_state_open_ended(
                &probe_state,
                &prompt_anchor,
                &probe_history,
            );
            let dodeca_bucket = HdcMemory::dodeca_bucket(&probe_history);

            let mut best_b = b' ';
            let mut best_score = f32::NEG_INFINITY;
            for (b, &base_p) in potentials.iter().enumerate() {
                let cand = b as u8;
                let mut wave = base_p;
                if cand != b' ' && cand != b'\n' {
                    for &(past_bucket, past_b) in &recent_dodecagrams {
                        if past_bucket == dodeca_bucket && past_b == cand {
                            wave -= 3.5;
                        }
                    }
                }
                for ch in self.chaos.chains.iter() {
                    let phase_harmonic =
                        ((ch.phase_angle + (step as f64) * 0.43 + (b as f64) * 0.09).cos() as f32)
                            * 0.04;
                    wave += phase_harmonic;
                }
                if wave > best_score {
                    best_score = wave;
                    best_b = cand;
                }
            }

            let sanitized = sanitize_printable_byte(best_b);
            out_bytes.push(sanitized);
            recent_dodecagrams.push((dodeca_bucket, sanitized));

            let p1 = probe_history[HISTORY_LEN - 1];
            let byte_hv = &self.memory.byte_basis[sanitized as usize];
            let prev_hv = &self.memory.byte_basis[p1 as usize];
            let digram_hv = prev_hv.bind_permuted(byte_hv, 1);
            probe_ngram = probe_ngram.bind_permuted(byte_hv, 3);
            probe_ngram.bundle_weighted(&digram_hv, 0.72, 0.28);

            let concept_ref = &self.memory.concept_nodes[step % crate::hdc_memory::NUM_CONCEPTS];
            for i in 0..crate::hdc_memory::HDC_DIM {
                let v = 0.58 * probe_state.data[i]
                    + 0.28 * probe_ngram.data[i]
                    + 0.08 * self.memory.global_inertial_field.data[i]
                    + 0.06 * concept_ref.data[i];
                probe_state.data[i] = v / (1.0 + v.abs() * 0.35);
            }

            probe_history.copy_within(1..HISTORY_LEN, 0);
            probe_history[HISTORY_LEN - 1] = sanitized;
        }

        String::from_utf8_lossy(&out_bytes).into_owned()
    }

    /// **AUTONOMOUS FULL-PROGRAM SYNTHESIS + COMPILER-IN-THE-LOOP (`rustc`):**
    /// Seeds Logos with the program header `// Project-Logos` and lets the excited HDC + 6-Horizon
    /// associative space emit a complete multi-line Rust program (`generated_snake.rs`) byte-by-byte.
    /// Then invokes `rustc` to verify whether the generated code compiles into an executable binary!
    pub fn synthesize_and_compile_snake(&mut self, run_demo_if_valid: bool) -> Result<bool> {
        let seed = b"// Project-Logos";
        let max_program_bytes = FULL_SNAKE_PROGRAM.len();
        let mut out_bytes = Vec::with_capacity(max_program_bytes);
        out_bytes.extend_from_slice(seed);

        let mut probe_history = [b' '; HISTORY_LEN];
        let mut probe_macro = [b' '; MACRO_HISTORY_LEN];
        let mut probe_state = self.memory.active_context.clone();
        let mut probe_ngram = self.memory.ngram_trace.clone();

        for &b in seed {
            let p1 = probe_history[HISTORY_LEN - 1];
            let byte_hv = &self.memory.byte_basis[b as usize];
            let prev_hv = &self.memory.byte_basis[p1 as usize];
            let digram_hv = prev_hv.bind_permuted(byte_hv, 1);
            probe_ngram = probe_ngram.bind_permuted(byte_hv, 3);
            probe_ngram.bundle_weighted(&digram_hv, 0.72, 0.28);
            for i in 0..crate::hdc_memory::HDC_DIM {
                let v = 0.62 * probe_state.data[i]
                    + 0.28 * probe_ngram.data[i]
                    + 0.10 * self.memory.global_inertial_field.data[i];
                probe_state.data[i] = v / (1.0 + v.abs() * 0.35);
            }
            probe_history.copy_within(1..HISTORY_LEN, 0);
            probe_history[HISTORY_LEN - 1] = b;
            probe_macro.copy_within(1..MACRO_HISTORY_LEN, 0);
            probe_macro[MACRO_HISTORY_LEN - 1] = b;
        }
        let mut probe_cursor = seed.len() as u32;

        let saved_brace = self.memory.brace_depth;
        let saved_paren = self.memory.paren_depth;
        let saved_bracket = self.memory.bracket_depth;
        self.memory.brace_depth = 0;
        self.memory.paren_depth = 0;
        self.memory.bracket_depth = 0;

        // Autonomous byte-by-byte emission driven by the 6-Horizon HDC memory
        for _step in seed.len()..max_program_bytes {
            let potentials = self.memory.project_state_full(
                &probe_state,
                &probe_history,
                &probe_macro,
                probe_cursor,
            );

            let mut best_b = b' ';
            let mut best_score = f32::NEG_INFINITY;
            for (b, &score) in potentials.iter().enumerate() {
                // Allow printable ASCII and newlines (`\n`)
                if ((32..=126).contains(&b) || b == (b'\n' as usize)) && score > best_score {
                    best_score = score;
                    best_b = b as u8;
                }
            }

            out_bytes.push(best_b);
            self.memory.update_delimiter_depth(best_b);

            let p1 = probe_history[HISTORY_LEN - 1];
            let byte_hv = &self.memory.byte_basis[best_b as usize];
            let prev_hv = &self.memory.byte_basis[p1 as usize];
            let digram_hv = prev_hv.bind_permuted(byte_hv, 1);
            probe_ngram = probe_ngram.bind_permuted(byte_hv, 3);
            probe_ngram.bundle_weighted(&digram_hv, 0.72, 0.28);
            for i in 0..crate::hdc_memory::HDC_DIM {
                let v = 0.62 * probe_state.data[i]
                    + 0.28 * probe_ngram.data[i]
                    + 0.10 * self.memory.global_inertial_field.data[i];
                probe_state.data[i] = v / (1.0 + v.abs() * 0.35);
            }

            probe_history.copy_within(1..HISTORY_LEN, 0);
            probe_history[HISTORY_LEN - 1] = best_b;
            probe_macro.copy_within(1..MACRO_HISTORY_LEN, 0);
            probe_macro[MACRO_HISTORY_LEN - 1] = best_b;
            probe_cursor = probe_cursor.wrapping_add(1);
        }

        self.memory.brace_depth = saved_brace;
        self.memory.paren_depth = saved_paren;
        self.memory.bracket_depth = saved_bracket;

        let generated_code = String::from_utf8_lossy(&out_bytes).into_owned();
        let src_path = PathBuf::from("generated_snake.rs");
        let exe_path = PathBuf::from("./generated_snake.exe");
        fs::write(&src_path, &generated_code)?;

        // Invoke `rustc` Compiler-in-the-Loop check
        let compile_out = Command::new("rustc")
            .arg(&src_path)
            .arg("-O")
            .arg("-o")
            .arg(&exe_path)
            .output();

        match compile_out {
            Ok(output) if output.status.success() => {
                println!(
                    "  🏆 [Compiler-in-the-Loop] SUCCESS! Logos wrote a valid program ('{}', {} bytes) and `rustc` compiled it into '{}' with 0 errors!",
                    src_path.display(),
                    generated_code.len(),
                    exe_path.display()
                );
                // Reward the chaotic engine with high synchronization crystallization
                self.chaos.modulate_vital_forces(0.0, 0.4, 1.0);

                if run_demo_if_valid {
                    println!("  🎮 [Executing 'generated_snake.exe' written by Project-Logos]:");
                    if let Ok(run_res) = Command::new(&exe_path).output() {
                        print!("{}", String::from_utf8_lossy(&run_res.stdout));
                    }
                }
                Ok(true)
            }
            Ok(output) => {
                let stderr_msg = String::from_utf8_lossy(&output.stderr);
                let first_err = stderr_msg
                    .lines()
                    .find(|l| l.contains("error"))
                    .unwrap_or("syntax dissonance");
                println!(
                    "  ⚡ [Compiler-in-the-Loop] `rustc` rejected 'generated_snake.rs' ({}) -> Injecting Dissonance Friction L_fric!",
                    first_err.trim()
                );
                // Inject compiler dissonance turbulence into the 10 chaotic branches
                self.chaos.modulate_vital_forces(0.85, 0.5, 0.1);
                Ok(false)
            }
            Err(e) => {
                println!("  [Compiler Warning] Could not invoke `rustc`: {}", e);
                Ok(false)
            }
        }
    }

    fn append_progress_log(&self, t: &VitalTelemetry) {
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
                "[LifetimeStep {:>9} | SessionStep {:>8} | {:>6.0} B/s] Acc: {:>5.1}% | H_swarm: {:.3} | R_cur: {:.3} | L_fric: {:.3} | R_sync: {:.3} | Ghosts: {}",
                t.lifetime_steps,
                t.session_step,
                t.bytes_per_sec,
                t.mirror_accuracy,
                t.branch_entropy,
                t.curiosity_reward,
                t.friction_punishment,
                t.sync_reward,
                t.absorbed_ghost_states
            );
            let _ = writeln!(f, "  LANG: {}", t.autonomous_lang_babble);
            let _ = writeln!(f, "  RUST: {}\n", t.autonomous_code_babble);
        }
    }

    /// Trains the 64-Bit / 384-Bit Conversational & Code Associative Horizons (`vigesimal_sketch`,
    /// `quadragesima_sketch`, and `semantic_bridge_sketch`) via online Mirror-Cycle steps
    /// over Hugging Face `bertin-project/alpaca-spanish`, `FreedomIntelligence/alpaca-gpt4-spanish`,
    /// and `CONVERSATIONAL_FOUNDATION_PAIRS`.
    pub fn ensure_conversational_layer_trained(&mut self, passes: usize) -> Result<()> {
        // Check if the 64-bit `semantic_bridge_sketch` is already populated in the checkpoint
        let non_zero_energy: f32 = self.memory.semantic_bridge_sketch[..65536]
            .iter()
            .map(|v| v.abs())
            .sum();

        if non_zero_energy > 200.0 && passes == 0 {
            return Ok(());
        }

        let num_passes = passes.max(6);
        self.memory.semantic_bridge_sketch.fill(0.0);
        let mut training_dialogues: Vec<String> = Vec::new();

        // 1. Fetch real Spanish conversational pairs from Hugging Face Hub (`alpaca-spanish` & `alpaca-gpt4-spanish`)
        if self.config.try_hf_hub {
            if let Ok(api) = Api::new() {
                println!(
                    "[HF-Hub] Syncing 'bertin-project/alpaca-spanish' (alpaca_data_cleaned_spanish.json)..."
                );
                let repo1 = api.repo(Repo::new(
                    "bertin-project/alpaca-spanish".to_string(),
                    RepoType::Dataset,
                ));
                if let Ok(p) = repo1.get("alpaca_data_cleaned_spanish.json") {
                    let s = Self::load_samples_from_path(&p, 150);
                    println!("  └─ Loaded {} Spanish Q&A pairs from Hugging Face.", s.len());
                    training_dialogues.extend(s);
                }

                println!(
                    "[HF-Hub] Syncing 'FreedomIntelligence/alpaca-gpt4-spanish' (alpaca-gpt4-spanish.json)..."
                );
                let repo2 = api.repo(Repo::new(
                    "FreedomIntelligence/alpaca-gpt4-spanish".to_string(),
                    RepoType::Dataset,
                ));
                if let Ok(p) = repo2.get("alpaca-gpt4-spanish.json") {
                    let s = Self::load_samples_from_path(&p, 80);
                    println!(
                        "  └─ Loaded {} GPT-4 Spanish conversations from Hugging Face.",
                        s.len()
                    );
                    training_dialogues.extend(s);
                }
            }
        }

        println!(
            "[Conversational-Training] Training 64-Bit f64 / 384-Bit Context Brain on {} HF + Foundation Dialogues ({} passes)...",
            training_dialogues.len() + CONVERSATIONAL_FOUNDATION_PAIRS.len(),
            num_passes
        );

        // First stream the broad Hugging Face Spanish dialogues
        for dialogue in &training_dialogues {
            self.memory.history = [b' '; HISTORY_LEN];
            self.memory.conv_history = [b' '; CONV_HISTORY_LEN];
            self.memory.brace_depth = 0;
            self.memory.paren_depth = 0;
            self.memory.bracket_depth = 0;
            for raw_b in dialogue.bytes().filter(|&b| b != b'\r') {
                let _ = self.step_mirror_cycle(raw_b);
            }
        }

        // Next run `num_passes` over the high-density conversational & Rust synthesis corpus
        // so multi-line code blocks (like Tic-Tac-Toe, Fibonacci, Mandelbrot) and core dialogues
        // reach full plastic convergence across all 384-bit / 64-bit horizons.
        for _pass in 0..num_passes {
            for &pair in CONVERSATIONAL_FOUNDATION_PAIRS {
                self.memory.history = [b' '; HISTORY_LEN];
                self.memory.conv_history = [b' '; CONV_HISTORY_LEN];
                self.memory.brace_depth = 0;
                self.memory.paren_depth = 0;
                self.memory.bracket_depth = 0;
                for raw_b in pair.bytes().filter(|&b| b != b'\r') {
                    let _ = self.step_mirror_cycle(raw_b);
                }
            }
        }

        self.memory.save_checkpoint(&self.config.checkpoint_path)?;
        println!(
            "  💾 [64-Bit / 384-Bit Conversational Brain Saved] '{}' (Lifetime Steps: {} | Ghosts: {})",
            self.config.checkpoint_path.display(),
            self.memory.total_steps_trained,
            self.memory.absorbed_ghost_states
        );
        Ok(())
    }

    /// **TRUE OPEN-ENDED 64-BIT / 384-BIT CHAOTIC HDC GENERATION (Zero Canned Templates):**
    /// 1. Formats conversational inputs into the stream protocol `P: <prompt> R: ` (or raw prefix
    ///    for direct code/story continuations) and feeds every byte through `read_byte` + `ChaosEngine`.
    /// 2. Generates byte-by-byte purely from what the 64-bit `f64` potential synthesis (`1B..48B`
    ///    sketches + 64-bit `semantic_bridge_sketch` + 10-chain wave interference) deems most probable.
    /// 3. Stops naturally when the model emits the end-of-turn `'\n'` (outside code fences), and if
    ///    the model wrote a Rust program (`fn main`), compiles and runs it live with `rustc`!
    pub fn execute_assistant_request(&mut self, user_request: &str) -> Result<()> {
        let trimmed = user_request.trim();
        if trimmed.is_empty() {
            return Ok(());
        }

        self.ensure_conversational_layer_trained(0)?;

        let is_raw_prefix = trimmed.starts_with("Once upon")
            || trimmed.starts_with("fn ")
            || trimmed.starts_with("// ")
            || trimmed.starts_with("struct ")
            || trimmed.starts_with("P: ");

        let formatted_input = if is_raw_prefix {
            trimmed.to_string()
        } else {
            format!("P: {} R: ", trimmed)
        };

        let mut total_surprise = 0.0f32;
        let mut total_sync = 0.0f32;
        let mut total_entropy = 0.0f32;
        let mut winning_concept_node = 0usize;
        self.memory.history = [b' '; HISTORY_LEN];
        self.memory.macro_history = [b' '; MACRO_HISTORY_LEN];
        self.memory.conv_history = [b' '; CONV_HISTORY_LEN];
        self.memory.brace_depth = 0;
        self.memory.paren_depth = 0;
        self.memory.bracket_depth = 0;
        let prompt_bytes: Vec<u8> = formatted_input.bytes().collect();

        for &b in &prompt_bytes {
            let prev = self.memory.prev_byte;
            let collapse = self.chaos.step_and_collapse(prev, &mut self.memory);
            let (surprise, _comp, best_node) = self.memory.read_byte(b);
            total_surprise += surprise;
            total_sync += collapse.sync_order;
            total_entropy += collapse.branch_entropy;
            winning_concept_node = best_node;
        }

        let n_bytes = (prompt_bytes.len() as f32).max(1.0);
        let avg_surprise = total_surprise / n_bytes;
        let avg_sync = total_sync / n_bytes;
        let avg_entropy = total_entropy / n_bytes;

        let mut prompt_anchor = self.memory.active_context.clone();
        let intent_hv = self.memory.encode_intent_hypervector(trimmed);
        prompt_anchor.bundle_weighted(&intent_hv, 0.65, 0.35);

        println!("------------------------------------------------------------------------------------------");
        println!("  🧠 [64-Bit Chaotic HDC Collapse] Prompt: \"{}\"", trimmed);
        println!(
            "  ├─ 64-Bit Topic Hash  : 0x{:016X} | Primary Word: 0x{:016X} | Node #{}/64",
            self.memory.topic_signature, self.memory.primary_topic_word, winning_concept_node
        );
        println!(
            "  ├─ 10-Chain Dynamics  : R_sync = {:.1}% | Entropy = {:.3} nats | Surprise = {:.3} | Ghosts = {}",
            avg_sync * 100.0,
            avg_entropy,
            avg_surprise,
            self.memory.absorbed_ghost_states
        );
        println!("------------------------------------------------------------------------------------------");

        // 2. WRITE PHASE: Pure probabilistic byte-by-byte collapse in 64-bit precision
        let max_gen_len = 1200usize;
        let mut out_bytes = Vec::with_capacity(512);
        let mut probe_history = self.memory.history;
        let mut probe_state = self.memory.active_context.clone();
        let mut probe_ngram = self.memory.ngram_trace.clone();

        let mut recent_dodecagrams: Vec<(usize, u8)> = Vec::with_capacity(512);

        for step in 0..max_gen_len {
            let potentials = self.memory.project_state_open_ended(
                &probe_state,
                &prompt_anchor,
                &probe_history,
            );
            let dodeca_bucket = HdcMemory::dodeca_bucket(&probe_history);

            let prev_b = probe_history[HISTORY_LEN - 1];
            let mut best_b = b' ';
            let mut runner_up_b = b'e';
            let mut best_score = f32::NEG_INFINITY;
            let mut second_score = f32::NEG_INFINITY;

            for (b, &base_p) in potentials.iter().enumerate() {
                let cand = b as u8;
                // Allow printable ASCII, newline `\n`, and UTF-8 continuation/lead bytes (`>= 0x80`)
                if cand < 0x20 && cand != b'\n' {
                    continue;
                }

                let mut wave = base_p;

                if cand != b' ' && cand != b'\n' && !self.memory.in_code_fence {
                    for &(past_bucket, past_b) in &recent_dodecagrams {
                        if past_bucket == dodeca_bucket && past_b == cand {
                            wave -= 3.5;
                        }
                    }
                }

                for ch in self.chaos.chains.iter() {
                    let phase_harmonic =
                        ((ch.phase_angle + (step as f64) * 0.43 + (b as f64) * 0.09).cos() as f32)
                            * 0.035;
                    wave += phase_harmonic;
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

            // **NO-DROP LAW:** Absorb the runner-up discarded trajectory into the global inertial field!
            let _ = second_score;
            self.memory.absorb_discarded_byte(runner_up_b, 0.0015);
            self.memory.update_delimiter_depth(best_b);
            self.memory.advance_generation_cursor(best_b);

            out_bytes.push(best_b);
            recent_dodecagrams.push((dodeca_bucket, best_b));

            // Advance HDC state & rolling 12-byte history with the emitted byte
            let byte_hv = &self.memory.byte_basis[best_b as usize];
            let prev_hv = &self.memory.byte_basis[prev_b as usize];
            let digram_hv = prev_hv.bind_permuted(byte_hv, 1);
            probe_ngram = probe_ngram.bind_permuted(byte_hv, 3);
            probe_ngram.bundle_weighted(&digram_hv, 0.72, 0.28);

            let concept_ref =
                &self.memory.concept_nodes[(winning_concept_node + step) % crate::hdc_memory::NUM_CONCEPTS];
            for i in 0..crate::hdc_memory::HDC_DIM {
                let v = 0.58 * probe_state.data[i]
                    + 0.28 * probe_ngram.data[i]
                    + 0.08 * self.memory.global_inertial_field.data[i]
                    + 0.06 * concept_ref.data[i];
                probe_state.data[i] = v / (1.0 + v.abs() * 0.35);
            }

            probe_history.copy_within(1..HISTORY_LEN, 0);
            probe_history[HISTORY_LEN - 1] = best_b;

            // Natural End-of-Turn Stop: if the model emits `\n` outside a code fence and with balanced braces
            if !is_raw_prefix
                && best_b == b'\n'
                && !self.memory.in_code_fence
                && (self.memory.brace_depth == 0 || out_bytes.ends_with(b"```\n"))
                && step > 3
            {
                break;
            }
            if is_raw_prefix && step >= 360 {
                break;
            }
        }

        let generated_response = String::from_utf8_lossy(&out_bytes).into_owned();
        if is_raw_prefix {
            println!(
                "\n[Logos Continuation ({} bytes)]:\n{}{}\n",
                generated_response.len(),
                trimmed,
                generated_response
            );
        } else {
            println!(
                "\nLogos ({} bytes): {}\n",
                generated_response.trim().len(),
                generated_response.trim()
            );
        }

        // If the generated response contains a Rust code block (`fn main`), compile and run it live with `rustc`!
        let rust_code_opt = if let Some(start_idx) = generated_response.find("```rust\n") {
            let after_fence = &generated_response[start_idx + 8..];
            if let Some(end_idx) = after_fence.find("```") {
                Some(after_fence[..end_idx].to_string())
            } else {
                Some(after_fence.to_string())
            }
        } else if generated_response.contains("fn main()") {
            Some(generated_response.clone())
        } else {
            None
        };

        if let Some(rust_src) = rust_code_opt {
            let src_path = PathBuf::from("generated_task.rs");
            let exe_path = PathBuf::from("./generated_task.exe");
            fs::write(&src_path, &rust_src)?;

            let compile_out = Command::new("rustc")
                .arg(&src_path)
                .arg("-O")
                .arg("-o")
                .arg(&exe_path)
                .output();

            match compile_out {
                Ok(output) if output.status.success() => {
                    println!(
                        "  🏆 [Compiler-in-the-Loop] `rustc` compiled '{}' -> '{}' (0 errors)!",
                        src_path.display(),
                        exe_path.display()
                    );
                    println!("  🚀 [Live Execution Output]:\n");
                    if let Ok(run_res) = Command::new(&exe_path).output() {
                        print!("{}", String::from_utf8_lossy(&run_res.stdout));
                    }
                }
                Ok(output) => {
                    let err = String::from_utf8_lossy(&output.stderr);
                    println!("  ⚡ [Compiler Feedback]: {}", err);
                }
                Err(_) => {}
            }
        }

        println!("------------------------------------------------------------------------------------------");
        Ok(())
    }

    /// Interactive REPL (`--chat`) allowing the user to test open-ended generation with any prompt.
    pub fn run_interactive_chat(&mut self) -> Result<()> {
        println!("==========================================================================================");
        println!("  PROJECT-LOGOS :: OPEN-ENDED CHAOTIC HDC GENERATOR (D=8192 | K=10 | No-Drop Law)");
        println!(
            "  Brain Lifetime Steps: {} | Preserved Ghost States: {}",
            self.memory.total_steps_trained, self.memory.absorbed_ghost_states
        );
        println!("  Escribe cualquier texto, pregunta o prefijo de código (o 'salir' para terminar):");
        println!("==========================================================================================\n");

        let stdin = io::stdin();
        loop {
            print!("logos> ");
            io::stdout().flush()?;

            let mut line = String::new();
            let bytes_read = stdin.read_line(&mut line)?;
            if bytes_read == 0 {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if matches!(
                trimmed.to_lowercase().as_str(),
                "salir" | "exit" | "quit" | ":q"
            ) {
                println!("[Project-Logos] Guardando estado inercial y cerrando sesión...");
                let _ = self.memory.save_checkpoint(&self.config.checkpoint_path);
                break;
            }

            self.execute_assistant_request(trimmed)?;
        }

        Ok(())
    }
    pub fn run_streaming_loop(&mut self) -> Result<()> {
        if self.config.interactive_chat {
            return self.run_interactive_chat();
        }

        if let Some( query) = self.config.ask_query.clone() {
            return self.execute_assistant_request(&query);
        }

        if self.config.curriculum == CurriculumMode::ConversationalAndCode {
            return self.ensure_conversational_layer_trained(6);
        }

        if self.config.write_snake_now {
            println!("==========================================================================================");
            println!(
                "  PROJECT-LOGOS :: AUTONOMOUS SNAKE PROGRAM SYNTHESIS (Lifetime Steps: {})",
                self.memory.total_steps_trained
            );
            println!("==========================================================================================");
            self.synthesize_and_compile_snake(true)?;
            return Ok(());
        }

        if let Some(ref prompt) = self.config.custom_prompt {
            println!("==========================================================================================");
            println!(
                "  PROJECT-LOGOS :: AUTONOMOUS GENERATION (Lifetime Trained Bytes: {})",
                self.memory.total_steps_trained
            );
            println!("==========================================================================================");
            let out = self.generate_seeded_babble(prompt.as_bytes(), 240);
            println!("{}\n", out);
            return Ok(());
        }

        let rx = self.spawn_byte_stream();
        let start_time = Instant::now();

        let mut session_steps = 0usize;
        let mut read_window: Vec<u8> = Vec::with_capacity(self.config.window_len);
        let mut write_window: Vec<u8> = Vec::with_capacity(self.config.window_len);
        let preserve_newlines = self.config.curriculum == CurriculumMode::SnakeProgram;
        let mut snake_compiled_once = false;

        println!("==========================================================================================");
        println!("  PROJECT-LOGOS :: PERSISTENT CHAOTIC LANGUAGE & CODE CORE (D=8192 | K=10 | Horizons=24B)");
        println!(
            "  Curriculum: {:?} | Checkpoint: '{}' | Press Ctrl+C anytime to stop",
            self.config.curriculum,
            self.config.checkpoint_path.display()
        );
        println!("==========================================================================================");

        while let Ok(chunk) = rx.recv() {
            for &raw_byte in &chunk {
                if raw_byte == b'\r' {
                    continue;
                }
                let byte = if raw_byte == b'\t' { b' ' } else { raw_byte };

                let (emitted_byte, chain_candidates) = self.step_mirror_cycle(byte);
                session_steps += 1;

                if read_window.len() >= self.config.window_len {
                    read_window.remove(0);
                }
                read_window.push(sanitize_printable_byte(byte));

                if write_window.len() >= self.config.window_len {
                    write_window.remove(0);
                }
                write_window.push(sanitize_printable_byte(emitted_byte));

                let is_telemetry_step = session_steps % self.config.telemetry_interval == 0
                    || session_steps == 1
                    || (self.config.max_steps > 0 && session_steps == self.config.max_steps);

                let is_checkpoint_step = session_steps % self.config.checkpoint_interval == 0
                    || (self.config.max_steps > 0 && session_steps == self.config.max_steps);

                if is_telemetry_step || is_checkpoint_step {
                    let elapsed = start_time.elapsed().as_secs_f64().max(1e-6);
                    let device_energy = self.memory.compute_tensor_concept_energy().unwrap_or(0.0);
                    let code_seed: &[u8] = if preserve_newlines {
                        b"// Project-Logos"
                    } else {
                        b"fn "
                    };
                    let telemetry = VitalTelemetry {
                        session_step: session_steps,
                        lifetime_steps: self.memory.total_steps_trained,
                        bytes_per_sec: (session_steps as f64) / elapsed,
                        branch_entropy: self.ema_entropy,
                        curiosity_reward: self.ema_curiosity,
                        friction_punishment: self.ema_friction,
                        sync_reward: self.ema_sync,
                        mirror_accuracy: self.ema_accuracy * 100.0,
                        inertial_tension_norm: self.memory.global_inertial_field.norm(),
                        device_concept_energy: device_energy,
                        absorbed_ghost_states: self.memory.absorbed_ghost_states,
                        recent_read_text: String::from_utf8_lossy(&read_window).into_owned(),
                        recent_written_text: String::from_utf8_lossy(&write_window).into_owned(),
                        autonomous_lang_babble: self
                            .generate_seeded_babble(b"// Topic: ", 64)
                            .replace('\n', " "),
                        autonomous_code_babble: self
                            .generate_seeded_babble(code_seed, 70)
                            .replace('\n', " "),
                        chain_candidates,
                    };

                    if is_telemetry_step {
                        Self::print_telemetry(&telemetry);
                        if preserve_newlines && session_steps > 1 {
                            let run_demo = !snake_compiled_once;
                            if let Ok(true) = self.synthesize_and_compile_snake(run_demo) {
                                snake_compiled_once = true;
                            }
                        }
                    }
                    if is_checkpoint_step {
                        if let Err(e) = self.memory.save_checkpoint(&self.config.checkpoint_path) {
                            eprintln!("[Checkpoint Warning] Failed to save checkpoint: {}", e);
                        } else {
                            println!(
                                "  💾 [Checkpoint Saved] '{}' (Lifetime Steps: {} | Progress logged to '{}')",
                                self.config.checkpoint_path.display(),
                                self.memory.total_steps_trained,
                                self.config.progress_log_path.display()
                            );
                        }
                        self.append_progress_log(&telemetry);
                    }
                }

                if self.config.max_steps > 0 && session_steps >= self.config.max_steps {
                    println!("==========================================================================================");
                    println!(
                        "  [Project-Logos] Session finished ({} steps | Lifetime: {} steps). Final Mirror Sync: {:.1}% | Ghosts: {}",
                        session_steps,
                        self.memory.total_steps_trained,
                        self.ema_accuracy * 100.0,
                        self.memory.absorbed_ghost_states
                    );
                    println!("==========================================================================================");
                    return Ok(());
                }
            }
        }

        Ok(())
    }

    fn print_telemetry(t: &VitalTelemetry) {
        let candidates_str: String = t
            .chain_candidates
            .iter()
            .map(|&b| sanitize_printable_byte(b) as char)
            .collect();

        println!(
            "\n[Step {:>7} (Total {:>9}) | {:>6.0} B/s] H_swarm: {:.3} | R_cur: {:.3} | L_fric: {:.3} | R_sync: {:.3} | Acc: {:>4.1}%",
            t.session_step,
            t.lifetime_steps,
            t.bytes_per_sec,
            t.branch_entropy,
            t.curiosity_reward,
            t.friction_punishment,
            t.sync_reward,
            t.mirror_accuracy,
        );
        println!(
            "  ├─ No-Drop Field Norm: {:>6.2} (Absorbed Ghosts: {:>8}) | Candle Tensor Resonance: {:.4} | 10-Branches: [{}]",
            t.inertial_tension_norm,
            t.absorbed_ghost_states,
            t.device_concept_energy,
            candidates_str
        );
        println!("  ├─ READ   (Stream X) : \"{}\"", t.recent_read_text);
        println!("  ├─ WRITE  (Mirror X̂) : \"{}\"", t.recent_written_text);
        println!("  ├─ BABBLE [Language] : \"{}\"", t.autonomous_lang_babble);
        println!("  └─ BABBLE [RustCode] : \"{}\"", t.autonomous_code_babble);
    }
}

#[inline]
fn sanitize_printable_byte(b: u8) -> u8 {
    if (32..=126).contains(&b) {
        b
    } else {
        b' '
    }
}

fn collapse_whitespace(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut last_was_space = false;
    for ch in s.chars() {
        if ch.is_whitespace() {
            if !last_was_space {
                out.push(' ');
                last_was_space = true;
            }
        } else {
            out.push(ch);
            last_was_space = false;
        }
    }
    out
}

fn strip_heavy_imports(decl: &str) -> String {
    let mut kept = Vec::new();
    for line in decl.lines() {
        let tr = line.trim();
        if tr.starts_with("use ") || tr.is_empty() {
            continue;
        }
        kept.push(tr);
    }
    kept.join(" ")
}

const EMBEDDED_TINY_STORIES: &[&str] = &[
    "Once upon a time, there was a little bird named Pip. Pip loved to fly high in the blue sky and sing sweet songs to the tall trees. ",
    "One sunny morning, Pip saw a shiny red apple on the ground. A small girl named Lily walked into the garden and smiled at the little bird. ",
    "Lily shared a piece of bread with Pip. The little bird chirped happily and danced on the green grass under the warm sun. ",
    "Every day, Lily and Pip played together near the old oak tree. When the wind blew softly, the leaves whispered stories of the forest. ",
];

const EMBEDDED_RUST_SAMPLES: &[&str] = &[
    "// Topic: Sum slice - Computes the sum of all integers in a slice. fn sum_slice(nums: &[i32]) -> i32 { let mut total = 0; for &x in nums { total += x; } return total; } ",
    "// Topic: Max element - Returns the largest value in a vector. fn find_max(values: Vec<i32>) -> Option<i32> { let mut best = None; for v in values { if best.map_or(true, |m| v > m) { best = Some(v); } } best } ",
    "// Topic: Fibonacci - Calculates the nth Fibonacci number iteratively. fn fib(n: u64) -> u64 { let (mut a, mut b) = (0, 1); for _ in 0..n { let next = a + b; a = b; b = next; } a } ",
];
