//! # Module: `hdc_memory`
//! Hyperdimensional Computing (HDC) Associative Space ($D = 8192$) implementing the **No-Drop Law**,
//! Multi-Scale Lexical Horizons (1B, 2B, 4B, 7B, 12B, 24B, 48B), a per-word conversational
//! bridge (each prompt word, weighted by learned rarity, conditions the next answer byte),
//! Structural Code Syntax Tension, and Atomic Binary Checkpointing (`logos_brain.bin`).
//!
//! Sample protocol on the byte stream:
//! - Conversational samples: `P: <prompt> R: <answer>` followed by [`END_OF_SAMPLE`].
//! - Plain text samples (stories, code): `<text>` followed by [`END_OF_SAMPLE`].

use crate::context_tables::{
    ContextTables, T_BRIDGE, T_O1, T_O2, T_O4, T_O7, T_O12, T_O24, T_O48, T_W2, T_WQ, T_B2, TableLog,
    context_key,
};
use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use rayon::prelude::*;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;

pub use crate::context_tables::{COUNT_LIMIT, COUNT_PRIOR};
use crate::plan::{AnswerTokenizer, AnswerWord, PlanStep};

/// Global Hyperdimensional Space Dimensionality ($D = 8192$).
pub const HDC_DIM: usize = 8192;

/// Number of emergent conceptual attractors in the internal graph $G$.
pub const NUM_CONCEPTS: usize = 64;

/// Mixing vectors (the largest mode, `Plan`, uses 240). The first [`NUM_CONCEPTS`] are stored
/// where V6 always stored them; the rest in the optional `PLAN` block.
pub const NUM_MIX_SETS: usize = 240;

/// Byte vocabulary size (`u8` raw stream: 0..=255).
pub const BYTE_VOCAB: usize = 256;

/// Buckets of the learned word document-frequency table (used for rarity / IDF weights).
pub const WORD_DF_BUCKETS: usize = 65536;

/// Maximum number of distinct content words kept from a prompt.
pub const MAX_PROMPT_WORDS: usize = 16;

/// Number of trailing answer bytes that, together with each prompt word, key the bridge.
pub const BRIDGE_CONTEXT_BYTES: usize = 3;

/// Byte that terminates every training sample (ASCII ETX, "end of text").
pub const END_OF_SAMPLE: u8 = 0x03;

/// Rolling history window length (12 bytes / 96 bits).
pub const HISTORY_LEN: usize = 12;

/// Extended rolling conversational history window length (48 bytes / 384 bits).
pub const CONV_HISTORY_LEN: usize = 48;

const CHECKPOINT_MAGIC: &[u8; 8] = b"LOGOS_V6";

/// The byte readout only ever uses 1 of every 8 HDC dimensions of each byte's row
/// (dimensions `(b & 7) + 8k`), so `write_projection` stores just those: 256 x 1024.
pub const PROJ_DIM: usize = HDC_DIM / 8;

/// Number of prediction components mixed into the byte potentials.
pub const NUM_COMPONENTS: usize = 16;

/// Names of the prediction components, in the order of [`ComponentScores::c`].
pub const COMPONENT_NAMES: [&str; NUM_COMPONENTS] = [
    "hdc", "1B", "2B", "4B", "7B", "12B", "24B", "48B", "puente", "sintaxis", "habituacion",
    "pal2", "palP", "puente2", "objetivo", "fin",
];

/// Components that existed before the word model: checkpoints store these weights where they
/// always did and the rest in the optional block at the end.
pub const LEGACY_COMPONENTS: usize = 11;
/// Components up to the word model (stored in the `WORD` block); the rest go in `PLAN`.
pub const WORD_COMPONENTS_END: usize = 13;

/// Starting mixing weights. The context tables and the bridge give log-probabilities, so a
/// geometric mixture starts from small positive weights; habituation is subtracted. The
/// `Unica` and `Concepto` mixers learn from here; `Fija` keeps them.
pub const DEFAULT_MIX: [f32; NUM_COMPONENTS] =
    [0.05, 0.10, 0.15, 0.20, 0.20, 0.20, 0.15, 0.15, 0.20, 1.0, -1.0, 0.15, 0.15, 0.15, 0.15, 0.15];

/// Decay of the running context mean used to center concept competition (~500 bytes).
const CONTEXT_MEAN_DECAY: f32 = 0.998;

/// Strength of the frequency penalty in concept competition. Measured on 400 KB: 0 -> 6 nodes
/// in use, 1 -> 18, 3 -> 33 (out of 64), with no BPB cost.
pub const CONCEPT_CONSCIENCE: f32 = 3.0;

/// How the prediction components are combined.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixerMode {
    /// Hand-tuned weights inherited from the original code ([`DEFAULT_MIX`]), never updated.
    Fija,
    /// One weight vector learned online for every context.
    Unica,
    /// One weight vector per conceptual node; the node that won the last read selects it.
    Concepto,
    /// One weight vector per (longest context order found in the tables: none, 4, 7, 12, 24
    /// or 48 bytes) x (inside an answer or not): 12 vectors. Lets the mixer trust the bridge
    /// or the short orders less when a long context matched, and tell "not found" from "flat".
    Orden,
    /// Like `Orden`, times how much the longest context can be trusted (seen < 2 times, 2..8
    /// or 8+ times, with one or several next bytes): 60 vectors.
    Confianza,
    /// Like `Confianza`, times the state of the answer's plan: no plan (or outside an answer),
    /// plan pending with bridge support, plan used up, plan pending without bridge support:
    /// 240 vectors. Only the vector of the current state learns, so the weights for a pending
    /// or used-up plan are not touched while plans are still empty.
    Plan,
}

impl MixerMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "fija" => Some(Self::Fija),
            "unica" | "única" => Some(Self::Unica),
            "concepto" => Some(Self::Concepto),
            "orden" => Some(Self::Orden),
            "confianza" => Some(Self::Confianza),
            "plan" => Some(Self::Plan),
            _ => None,
        }
    }
    fn to_byte(self) -> u8 {
        match self {
            Self::Fija => 0,
            Self::Unica => 1,
            Self::Concepto => 2,
            Self::Orden => 3,
            Self::Confianza => 4,
            Self::Plan => 5,
        }
    }
    fn from_byte(b: u8) -> Self {
        match b {
            1 => Self::Unica,
            2 => Self::Concepto,
            3 => Self::Orden,
            4 => Self::Confianza,
            5 => Self::Plan,
            _ => Self::Fija,
        }
    }
}

/// Default learning rate of the online mixer (normalized update, see `update_mixer`).
/// Measured on 400 KB: 0.005 -> 2.777 BPB, 0.02 -> 2.810, 0.08 -> 2.798.
pub const DEFAULT_MIXER_LR: f32 = 0.005;

/// Per-component scores for each of the 256 candidate bytes.
#[derive(Clone)]
pub struct ComponentScores {
    pub c: [[f32; BYTE_VOCAB]; NUM_COMPONENTS],
    /// Mixing vector for [`MixerMode::Orden`]: 2 x (longest order found: 0 = none, 1 = 4 B,
    /// 2 = 7 B, 3 = 12 B, 4 = 24 B, 5 = 48 B) + (1 inside an answer).
    pub order_set: usize,
    /// Mixing vector for [`MixerMode::Confianza`]: `order_set` x 5 + confidence of the longest
    /// context found (0..4, see [`crate::context_tables::SparseTable::log_probs`]).
    pub conf_set: usize,
    /// Mixing vector for [`MixerMode::Plan`]: `conf_set` x 4 + plan state (0 none, 1 pending
    /// with bridge support, 2 used up, 3 pending without bridge support).
    pub plan_set: usize,
    /// Whether each sparse table had the current context: 4, 7, 12, 24, 48 B, the bridge and
    /// the two word tables and the pair bridge (diagnostics in `evaluar`).
    pub hits: [bool; 9],
}

/// Marks the optional block at the end of a checkpoint with the word model.
const WORD_BLOCK_MAGIC: &[u8; 4] = b"WORD";
/// Marks the optional block with the plan tables (after the `WORD` block).
const PLAN_BLOCK_MAGIC: &[u8; 4] = b"PLAN";

/// Initial value of the raw-prompt fallback hash (FNV-1a offset basis).
const RAW_PROMPT_SEED: u64 = 0xCBF2_9CE4_8422_2325;

/// Cache-line aligned Hypervector in $\mathbb{R}^{8192}$.
#[repr(align(64))]
#[derive(Clone)]
pub struct HyperVector {
    pub data: [f32; HDC_DIM],
}

impl HyperVector {
    /// Creates a zero-initialized hypervector.
    #[inline]
    pub fn zeros() -> Self {
        Self {
            data: [0.0f32; HDC_DIM],
        }
    }

    /// Deterministic chaotic generation of a quasi-orthogonal bipolar hypervector in $\{-1, +1\}^{8192}$
    /// seeded solely by byte value and structural index (no `rand` crate).
    pub fn deterministic_chaotic_basis(seed_byte: u8, salt: u64) -> Self {
        let mut data = [0.0f32; HDC_DIM];
        let mut x = ((seed_byte as f64 + 1.0) * 0.0038910505836575876
            + (salt as f64 * 0.6180339887498949))
            .fract();
        if x <= 0.0001 || x >= 0.9999 {
            x = 0.3141592653589793;
        }
        let r = 3.9987654321_f64;

        for (i, val) in data.iter_mut().enumerate() {
            let logistic = r * x * (1.0 - x);
            let tent = if x < 0.5 { 1.999 * x } else { 1.999 * (1.0 - x) };
            let phase = ((i as f64) * 0.0007669903939428206).sin() * 0.5 + 0.5;
            x = (0.65 * logistic + 0.25 * tent + 0.10 * phase).fract();
            *val = if x >= 0.5 { 1.0 } else { -1.0 };
        }
        Self { data }
    }

    /// L2 norm of the hypervector.
    #[inline]
    pub fn norm(&self) -> f32 {
        dot_f32(&self.data, &self.data).sqrt().max(1e-8)
    }

    /// Dot product (16 independent accumulators so it vectorizes).
    #[inline]
    pub fn dot(&self, other: &Self) -> f32 {
        dot_f32(&self.data, &other.data)
    }

    /// Cosine similarity between two hypervectors in $\mathbb{R}^{8192}$.
    #[inline]
    pub fn cosine_similarity(&self, other: &Self) -> f32 {
        let dot = self.dot(other);
        dot / (self.norm() * other.norm())
    }

    /// Binding operation ($\otimes$) with circular permutation ($\Pi^{\text{shift}}$) for sequence order.
    pub fn bind_permuted(&self, other: &Self, shift: usize) -> Self {
        let mut out = Self::zeros();
        let s = shift & (HDC_DIM - 1);
        for i in 0..HDC_DIM {
            let shifted_idx = (i + s) & (HDC_DIM - 1);
            out.data[i] = self.data[shifted_idx] * other.data[i];
        }
        out
    }

    /// Bundling / superposition ($+$) with explicit retention weights.
    #[inline]
    pub fn bundle_weighted(&mut self, incoming: &Self, keep_weight: f32, incoming_weight: f32) {
        for (s, &x) in self.data.iter_mut().zip(incoming.data.iter()) {
            let v = *s * keep_weight + x * incoming_weight;
            *s = v / (1.0 + v.abs() * 0.35).max(1.0);
        }
    }
}

/// Dot product of two equal-length slices with 16 independent accumulators, which lets the
/// compiler use SIMD instead of one long serial chain of additions.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    const LANES: usize = 16;
    let mut acc = [0.0f32; LANES];
    let ca = a.chunks_exact(LANES);
    let cb = b.chunks_exact(LANES);
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..LANES {
            acc[i] += x[i] * y[i];
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        sum += x * y;
    }
    sum
}

/// Persistent Hyperdimensional Memory & Conceptual Graph $G$ obeying the **No-Drop Law**.
#[derive(Clone)]
pub struct HdcMemory {
    /// Computation device (`Device::Cpu` or `Device::Cuda`).
    pub device: Device,
    /// Fixed deterministic basis hypervectors for each byte `0..=255` ($256 \times 8192$).
    pub byte_basis: Box<[HyperVector; BYTE_VOCAB]>,
    /// Global Inertial Field ($M_{\text{global}} \in \mathbb{R}^{8192}$):
    /// Stores the decaying superposition of all past states AND all rejected chaotic branches.
    pub global_inertial_field: HyperVector,
    /// Active Excited State of the conceptual graph $G$ ($S_{\text{active}} \in \mathbb{R}^{8192}$).
    pub active_context: HyperVector,
    /// Rolling N-gram horizon trace in HDC space.
    pub ngram_trace: HyperVector,
    /// Conceptual Attractor Prototypes ($64 \times 8192$) representing compressed byte patterns.
    pub concept_nodes: Vec<HyperVector>,
    /// Running mean of `active_context`; concept nodes compete on the centered context.
    pub context_mean: HyperVector,
    /// Recent win frequency of each conceptual node (exponential average).
    pub concept_tension: [f32; NUM_CONCEPTS],
    /// Wins of each node since this memory was created or loaded (diagnostics only).
    pub concept_wins: [u64; NUM_CONCEPTS],
    /// Cached L2 norm of every concept node (only the node that changes is recomputed).
    pub concept_norms: [f32; NUM_CONCEPTS],
    /// Plastic associative projection: for byte `b`, entry `k` weighs HDC dimension
    /// `(b & 7) + 8k` ($256 \times 1024$ flattened, see [`PROJ_DIM`]).
    pub write_projection: Vec<f32>,
    /// Context tables (1..48 bytes and the per-word bridge). Shared with the parallel
    /// readers during a round; see [`ContextTables`].
    pub tables: Arc<ContextTables>,
    /// While `Some`, learning writes table changes here instead of into `tables` (parallel
    /// readers; the log is applied after the round).
    pub table_log: Option<TableLog>,
    /// Learned document frequency of each prompt word (Count-Min-like hashed table).
    pub word_df: Vec<f32>,
    /// Learned document frequency of each answer keyword (document = answer).
    pub answer_df: Vec<f32>,
    /// Number of conversational samples (`P: ... R:`) whose words were counted in `word_df`.
    pub conversational_samples_seen: f64,
    /// When false (chat / evaluation) reading a prompt does not update `word_df`.
    pub learning_enabled: bool,
    /// Experiment (`--plan-oraculo`): the plan of each answer is the real answer's keywords.
    pub oracle_mode: bool,
    /// Keywords of the real answer for the next plan (oracle experiment).
    pub oracle_plan: Option<Vec<AnswerWord>>,
    /// Components switched off when predicting (`--apagar`, for experiments; not saved).
    pub disabled_components: [bool; NUM_COMPONENTS],
    /// Mixing weights: one vector per conceptual node (only vector 0 is used in `Unica` mode).
    pub mix_sets: Vec<[f32; NUM_COMPONENTS]>,
    /// How the components are combined (fixed, one learned vector, or one per concept).
    pub mixer_mode: MixerMode,
    /// Learning rate of the online mixer.
    pub mixer_lr: f32,
    /// Conceptual node that won the last `read_byte` (selects the mixing vector).
    pub last_concept: usize,
    /// Rolling 12-byte history buffer (`history[11]` is most recent `prev1`).
    pub history: [u8; HISTORY_LEN],
    /// Rolling 48-byte (384-bit) conversational history buffer.
    pub conv_history: [u8; CONV_HISTORY_LEN],
    /// Pre-read snapshot of `conv_history` for causal plasticity updates.
    pub prev_conv_history: [u8; CONV_HISTORY_LEN],
    /// True while reading the prompt `P: ...` segment before ` R: `.
    pub in_prompt_segment: bool,
    /// True while reading the answer `R: ...` segment, until [`END_OF_SAMPLE`].
    pub in_response_segment: bool,
    /// Pre-read snapshot of `in_response_segment` for causal plasticity updates.
    pub prev_in_response: bool,
    /// Incremental accent-normalized lowercase word buffer for word hashing.
    pub word_buf: [u8; 24],
    pub word_len: usize,
    /// Distinct content-word hashes of the current prompt (empty-prompt fallback: raw hash).
    pub prompt_words: Vec<u64>,
    /// FNV-1a hash of every normalized alphanumeric byte of the current prompt.
    pub prompt_raw_hash: u64,
    /// The prompt word with the highest learned rarity (0 = none), for the `wq` word table.
    pub prompt_top_word: u64,
    /// Pairs of the prompt's 3 rarest words, with weights (sum 1), for the pair bridge.
    pub prompt_pairs: Vec<(u64, f64)>,
    /// Content words of the answer being read or generated.
    pub answer_tok: AnswerTokenizer,
    /// Keyword candidates of the answer being read (learning only), for the skeleton.
    pub answer_words: Vec<AnswerWord>,
    /// Plan of the current answer: target keywords in order.
    pub plan: Vec<PlanStep>,
    /// Probability that the answer ends before its first keyword.
    pub plan_end_first: f32,
    /// Plan steps already written (bit i = step i).
    pub plan_consumed: u8,
    /// Highest plan step written so far (-1 = none).
    pub plan_last: i8,
    /// Structural code balance counters (`{}` braces, `()` parens, `[]` brackets).
    pub brace_depth: i32,
    pub paren_depth: i32,
    pub bracket_depth: i32,
    /// Empirical byte distribution observed in the stream.
    pub empirical_byte_dist: [f32; BYTE_VOCAB],
    /// Total count of failed/non-winning states absorbed under the No-Drop Law.
    pub absorbed_ghost_states: u64,
    /// Cumulative number of byte steps trained across all sessions.
    pub total_steps_trained: u64,
    /// Convenience aliases for the last two read bytes.
    pub prev_byte: u8,
    pub prev2_byte: u8,
}

impl HdcMemory {
    /// Initializes the $D = 8192$ Hyperdimensional Space and Conceptual Graph $G$.
    /// Total memory footprint is ~175 MB, strictly within the 8 GB VRAM / 48 GB RAM limits.
    pub fn new(device: Device) -> Result<Self> {
        Self::with_table_divisor(device, 1)
    }

    /// Memory whose sparse tables are 1/`divisor` of the real size (tests).
    pub fn with_table_divisor(device: Device, divisor: usize) -> Result<Self> {
        let mut basis_vec: Vec<HyperVector> = (0..BYTE_VOCAB)
            .into_par_iter()
            .map(|b| HyperVector::deterministic_chaotic_basis(b as u8, 0x9E37_79B9_7F4A_7C15))
            .collect();

        let mut write_projection = vec![0.0f32; BYTE_VOCAB * PROJ_DIM];
        for b in 0..BYTE_VOCAB {
            for k in 0..PROJ_DIM {
                write_projection[b * PROJ_DIM + k] = basis_vec[b].data[(b & 7) + 8 * k] * 0.015;
            }
        }

        let concept_nodes: Vec<HyperVector> = (0..NUM_CONCEPTS)
            .into_par_iter()
            .map(|c| {
                HyperVector::deterministic_chaotic_basis(
                    (c * 4) as u8,
                    0xBF58_476D_1CE4_E5B9 ^ (c as u64),
                )
            })
            .collect();

        let byte_basis: Box<[HyperVector; BYTE_VOCAB]> = basis_vec
            .drain(..)
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| anyhow::anyhow!("Failed to convert byte basis into fixed array"))?;

        Ok(Self {
            device,
            byte_basis,
            global_inertial_field: HyperVector::zeros(),
            active_context: HyperVector::zeros(),
            ngram_trace: HyperVector::zeros(),
            concept_norms: std::array::from_fn(|i| concept_nodes[i].norm()),
            concept_nodes,
            context_mean: HyperVector::zeros(),
            concept_tension: [1.0 / NUM_CONCEPTS as f32; NUM_CONCEPTS],
            concept_wins: [0; NUM_CONCEPTS],
            write_projection,
            tables: Arc::new(ContextTables::new(divisor)),
            table_log: None,
            word_df: vec![0.0f32; WORD_DF_BUCKETS],
            answer_df: vec![0.0f32; WORD_DF_BUCKETS],
            conversational_samples_seen: 0.0,
            learning_enabled: true,
            oracle_mode: false,
            oracle_plan: None,
            disabled_components: [false; NUM_COMPONENTS],
            mix_sets: vec![DEFAULT_MIX; NUM_MIX_SETS],
            mixer_mode: MixerMode::Fija,
            mixer_lr: DEFAULT_MIXER_LR,
            last_concept: 0,
            history: [b' '; HISTORY_LEN],
            conv_history: [b' '; CONV_HISTORY_LEN],
            prev_conv_history: [b' '; CONV_HISTORY_LEN],
            in_prompt_segment: false,
            in_response_segment: false,
            prev_in_response: false,
            word_buf: [0u8; 24],
            word_len: 0,
            prompt_words: Vec::with_capacity(MAX_PROMPT_WORDS),
            prompt_raw_hash: RAW_PROMPT_SEED,
            prompt_top_word: 0,
            prompt_pairs: Vec::new(),
            answer_tok: AnswerTokenizer::default(),
            answer_words: Vec::new(),
            plan: Vec::new(),
            plan_end_first: 0.0,
            plan_consumed: 0,
            plan_last: -1,
            brace_depth: 0,
            paren_depth: 0,
            bracket_depth: 0,
            empirical_byte_dist: [1.0 / (BYTE_VOCAB as f32); BYTE_VOCAB],
            absorbed_ghost_states: 0,
            total_steps_trained: 0,
            prev_byte: b' ',
            prev2_byte: b' ',
        })
    }

    /// Keys of the seven context tables for the context that ends at the last byte of
    /// `history` / `conv`: exact row indices for 1 and 2 bytes, 64-bit hashes for 4..48 bytes.
    #[inline]
    pub fn context_keys(history: &[u8; HISTORY_LEN], conv: &[u8; CONV_HISTORY_LEN]) -> [u64; 7] {
        let prev1 = history[HISTORY_LEN - 1] as u64;
        let prev2 = history[HISTORY_LEN - 2] as u64;
        [
            prev1,
            (prev2 << 8) | prev1,
            context_key(&history[HISTORY_LEN - 4..], 0x0400_0000_0000_0004),
            context_key(&history[HISTORY_LEN - 7..], 0x0700_0000_0000_0007),
            context_key(&history[HISTORY_LEN - 12..], 0x0C00_0000_0000_000C),
            context_key(&conv[CONV_HISTORY_LEN - 24..], 0x1800_0000_0000_0018),
            context_key(&conv[CONV_HISTORY_LEN - 48..], 0x3000_0000_0000_0030),
        ]
    }

    /// SplitMix64 finalizer used by every 64-bit hash in the bridge.
    #[inline]
    fn mix64(z: u64) -> u64 {
        crate::context_tables::mix64(z)
    }

    /// Hash of the last [`BRIDGE_CONTEXT_BYTES`] bytes of `history`.
    #[inline]
    pub fn bridge_context_hash(history: &[u8; HISTORY_LEN]) -> u64 {
        let mut h = 0x9E37_79B9_7F4A_7C15_u64;
        for &b in &history[HISTORY_LEN - BRIDGE_CONTEXT_BYTES..] {
            h = Self::mix64(h ^ (b as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
        }
        h
    }

    /// Key of `(prompt word, answer context)` in the bridge table.
    #[inline]
    pub fn bridge_key(word: u64, ctx_hash: u64) -> u64 {
        Self::mix64(word ^ ctx_hash.rotate_left(17) ^ 0xA5A3_5625_E79F_B12D)
    }

    /// Records a change of table `t`: into the log while it is active (parallel readers),
    /// otherwise directly into the tables.
    #[inline]
    fn learn(&mut self, t: usize, key: u64, byte: u8, amount: f32) {
        match &mut self.table_log {
            Some(log) => log.entries[t].push((key, byte, amount)),
            None => Arc::get_mut(&mut self.tables)
                .expect("las tablas están compartidas con otro lector: activa un TableLog")
                .update(t, key, byte, amount),
        }
    }

    /// Bucket of a word in the document-frequency table.
    #[inline]
    pub fn word_df_bucket(word: u64) -> usize {
        (Self::mix64(word ^ 0x5851_F42D_4C95_7F2D) as usize) & (WORD_DF_BUCKETS - 1)
    }

    /// Rarity weights of the current prompt words, normalized to sum 1.
    /// Words never seen during training get weight 0 (they carry no learned association).
    pub fn prompt_word_weights(&self) -> Vec<(u64, f64)> {
        let n = self.conversational_samples_seen;
        let mut weighted: Vec<(u64, f64)> = Vec::with_capacity(self.prompt_words.len());
        for &w in &self.prompt_words {
            let df = self.word_df[Self::word_df_bucket(w)] as f64;
            if df < 1.0 {
                continue;
            }
            let idf = ((n + 1.0) / (df + 0.5)).ln().max(0.05);
            weighted.push((w, idf));
        }
        let total: f64 = weighted.iter().map(|(_, x)| x).sum();
        if total > 0.0 {
            for item in weighted.iter_mut() {
                item.1 /= total;
            }
        }
        weighted
    }

    /// Flushes the current word in `self.word_buf[..self.word_len]` into `prompt_words`
    /// if it is a content word ($\ge 2$ chars, not a function word).
    #[inline]
    pub fn flush_topic_word(&mut self) {
        if self.word_len >= 2 {
            let w = &self.word_buf[..self.word_len];
            if !is_function_word(w) {
                let mut h = 0xCBF2_9CE4_8422_2325_u64;
                for &c in w {
                    h ^= c as u64;
                    h = h.wrapping_mul(0x1000_0000_01B3);
                }
                let h = Self::mix64(h);
                if self.prompt_words.len() < MAX_PROMPT_WORDS && !self.prompt_words.contains(&h) {
                    self.prompt_words.push(h);
                }
            }
        }
        self.word_len = 0;
    }

    /// Pushes one normalized prompt character into the word buffer and the raw prompt hash.
    #[inline]
    fn push_prompt_char(&mut self, ch: u8) {
        if self.word_len < self.word_buf.len() {
            self.word_buf[self.word_len] = ch;
            self.word_len += 1;
        }
        self.prompt_raw_hash = (self.prompt_raw_hash ^ ch as u64).wrapping_mul(0x1000_0000_01B3);
    }

    /// Called when ` R: ` closes the prompt: applies the empty-prompt fallback and,
    /// while learning, counts each prompt word once in the document-frequency table.
    fn close_prompt_segment(&mut self) {
        // The trailing 'R' of " R: " was buffered as a 1-char word and is discarded.
        self.word_len = 0;
        if self.prompt_words.is_empty() && self.prompt_raw_hash != RAW_PROMPT_SEED {
            // Prompt made only of function words (e.g. "que"): key it by its raw bytes
            // instead of a shared constant, so it cannot collide with other such prompts.
            self.prompt_words.push(Self::mix64(self.prompt_raw_hash));
        }
        if self.learning_enabled && !self.prompt_words.is_empty() {
            for &w in &self.prompt_words {
                let idx = Self::word_df_bucket(w);
                self.word_df[idx] += 1.0;
            }
            self.conversational_samples_seen += 1.0;
        }
        self.prompt_top_word = self
            .prompt_word_weights()
            .iter()
            .fold((0u64, 0.0f64), |best, &(w, x)| if x > best.1 { (w, x) } else { best })
            .0;
        let weights = self.prompt_word_weights();
        self.build_plan_state(&weights);
    }

    /// Keys of the two word tables for the context that ends at the last byte of `conv`:
    /// `(w2, wq)`. Words are runs of letters, digits and UTF-8 bytes, ASCII lowercased; the
    /// partial word being written is part of both keys (with the separator before the next
    /// byte when no word is in progress). `wq` adds `topic` (the prompt's rarest word).
    #[inline]
    pub fn word_keys(conv: &[u8; CONV_HISTORY_LEN], topic: u64) -> (u64, u64) {
        #[inline]
        fn letter(b: u8) -> bool {
            b.is_ascii_alphanumeric() || b >= 0x80
        }
        #[inline]
        fn take_word(conv: &[u8], i: &mut usize) -> u64 {
            let mut h = 0xCBF2_9CE4_8422_2325_u64;
            while *i > 0 && letter(conv[*i - 1]) {
                h = (h ^ conv[*i - 1].to_ascii_lowercase() as u64).wrapping_mul(0x1000_0000_01B3);
                *i -= 1;
            }
            h
        }
        let mut i = CONV_HISTORY_LEN;
        let last = conv[i - 1];
        let partial = take_word(conv, &mut i);
        let sep = if letter(last) { 0 } else { last as u64 + 1 };
        let mut words = [0u64; 2];
        for w in words.iter_mut() {
            while i > 0 && !letter(conv[i - 1]) {
                i -= 1;
            }
            *w = take_word(conv, &mut i);
        }
        let tail = Self::mix64(partial ^ sep.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let w2 = Self::mix64(Self::mix64(Self::mix64(0x5732_0000_0000_0002 ^ words[1]) ^ words[0]) ^ tail);
        let wq = Self::mix64(Self::mix64(Self::mix64(0x5751_0000_0000_0001 ^ topic) ^ words[0]) ^ tail);
        (w2, wq)
    }

    /// Updates the 384-bit `conv_history` and the prompt/answer segment state with byte `x`.
    #[inline]
    pub fn update_conversational_topic_state(&mut self, prev_raw: u8, x: u8) {
        self.conv_history.copy_within(1..CONV_HISTORY_LEN, 0);
        self.conv_history[CONV_HISTORY_LEN - 1] = x;

        if self.in_response_segment {
            if x == END_OF_SAMPLE {
                if let Some(w) = self.answer_tok.flush() {
                    self.on_answer_word(w);
                }
                self.learn_skeleton();
            } else if let Some(w) = self.answer_tok.push(x) {
                self.on_answer_word(w);
            }
        }

        if x == END_OF_SAMPLE {
            self.in_prompt_segment = false;
            self.in_response_segment = false;
            self.word_len = 0;
            return;
        }

        // Start of a `P: ` conversational prompt segment
        if &self.conv_history[CONV_HISTORY_LEN - 3..CONV_HISTORY_LEN] == b"P: "
            && !self.in_response_segment
        {
            self.in_prompt_segment = true;
            self.word_len = 0;
            self.prompt_words.clear();
            self.prompt_raw_hash = RAW_PROMPT_SEED;
            self.prompt_top_word = 0;
            self.clear_plan_state();
            return;
        }

        // Transition from `P: ...` into the ` R: ` answer segment
        if self.in_prompt_segment
            && &self.conv_history[CONV_HISTORY_LEN - 4..CONV_HISTORY_LEN] == b" R: "
        {
            self.in_prompt_segment = false;
            self.in_response_segment = true;
            self.close_prompt_segment();
            return;
        }

        if self.in_prompt_segment {
            // Normalize UTF-8 Spanish accents (`0xC3 0x..`) into ASCII lowercase letters
            if prev_raw == 0xC3 {
                let folded = match x {
                    0xA1 | 0x81 => Some(b'a'),
                    0xA9 | 0x89 => Some(b'e'),
                    0xAD | 0x8D => Some(b'i'),
                    0xB3 | 0x93 => Some(b'o'),
                    0xBA | 0x9A | 0xBC | 0x9C => Some(b'u'),
                    0xB1 | 0x91 => Some(b'n'),
                    _ => None,
                };
                if let Some(ch) = folded {
                    self.push_prompt_char(ch);
                    return;
                }
            }
            if x == 0xC3 {
                return;
            }
            if x.is_ascii_alphanumeric() {
                self.push_prompt_char(x.to_ascii_lowercase());
            } else {
                self.flush_topic_word();
            }
        }
    }

    /// Advances the conversational history during autonomous generation (`Write` phase).
    #[inline]
    pub fn advance_generation_cursor(&mut self, emitted: u8) {
        self.conv_history.copy_within(1..CONV_HISTORY_LEN, 0);
        self.conv_history[CONV_HISTORY_LEN - 1] = emitted;
        if self.in_response_segment {
            if let Some(w) = self.answer_tok.push(emitted) {
                self.on_answer_word(w);
            }
        }
    }

    /// Forgets the prompt pairs, the plan and the answer words.
    fn clear_plan_state(&mut self) {
        self.prompt_pairs.clear();
        self.answer_tok.reset();
        self.answer_words.clear();
        self.plan.clear();
        self.plan_end_first = 0.0;
        self.plan_consumed = 0;
        self.plan_last = -1;
    }

    /// A content word of the answer was completed: it is kept for the skeleton (learning) and,
    /// if it is a plan target, marked as written, in any order.
    fn on_answer_word(&mut self, w: AnswerWord) {
        if self.learning_enabled && self.answer_words.len() < 256 {
            self.answer_words.push(w);
        }
        if let Some(i) = self.plan.iter().position(|s| s.word.id == w.id) {
            self.plan_consumed |= 1 << i;
            self.plan_last = self.plan_last.max(i as i8);
        }
    }

    /// End of an answer while learning: its rarest words, in order, become skeleton
    /// transitions from every prompt word and pair; then the words are forgotten.
    fn learn_skeleton(&mut self) {
        if !self.learning_enabled || self.answer_words.is_empty() || self.prompt_words.is_empty() {
            self.answer_words.clear();
            return;
        }
        let n = self.conversational_samples_seen;
        let df = &self.answer_df;
        let keys = crate::plan::keywords(&self.answer_words, |id| {
            crate::plan::answer_idf(df[Self::word_df_bucket(id as u64)], n)
        });
        let mut seen: Vec<u32> = Vec::new();
        for w in &self.answer_words {
            if !seen.contains(&w.id) {
                seen.push(w.id);
                let b = Self::word_df_bucket(w.id as u64);
                self.answer_df[b] += 1.0;
            }
        }
        let mut seq = Vec::with_capacity(keys.len() + 2);
        seq.push(crate::plan::START);
        seq.extend(keys.iter().map(|k| k.id));
        seq.push(crate::plan::END);
        let questions: Vec<u64> = self
            .prompt_words
            .iter()
            .copied()
            .chain(self.prompt_pairs.iter().map(|p| p.0))
            .collect();
        for &q in &questions {
            for pair in seq.windows(2) {
                let key = crate::plan::transition_key(q, pair[0]);
                self.learn_skeleton_step(key, pair[1]);
            }
        }
        for k in &keys {
            self.learn_keyword(*k);
        }
        self.answer_words.clear();
    }

    fn learn_skeleton_step(&mut self, key: u64, next: u32) {
        match &mut self.table_log {
            Some(log) => log.skeleton.push((key, next, 1.0)),
            None => Arc::get_mut(&mut self.tables)
                .expect("las tablas están compartidas con otro lector: activa un TableLog")
                .skeleton
                .update(key, next, 1.0),
        }
    }

    fn learn_keyword(&mut self, w: AnswerWord) {
        match &mut self.table_log {
            Some(log) => log.lexicon.push(w),
            None => Arc::get_mut(&mut self.tables)
                .expect("las tablas están compartidas con otro lector: activa un TableLog")
                .lexicon
                .insert(&w),
        }
    }

    /// Hash of a pair of prompt words (the same in either order).
    #[inline]
    pub fn pair_hash(a: u64, b: u64) -> u64 {
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        Self::mix64(lo ^ hi.rotate_left(29) ^ 0x9A12_0000_0000_0002)
    }

    /// Builds the pairs of the prompt's rarest words and the plan of the answer.
    fn build_plan_state(&mut self, weights: &[(u64, f64)]) {
        let mut top: Vec<(u64, f64)> = weights.to_vec();
        top.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        top.truncate(3);
        self.prompt_pairs.clear();
        for i in 0..top.len() {
            for j in i + 1..top.len() {
                self.prompt_pairs.push((Self::pair_hash(top[i].0, top[j].0), top[i].1 * top[j].1));
            }
        }
        let total: f64 = self.prompt_pairs.iter().map(|p| p.1).sum();
        if total > 0.0 {
            for p in self.prompt_pairs.iter_mut() {
                p.1 /= total;
            }
        }
        let t = &*self.tables;
        let pairs = &self.prompt_pairs;
        let votes = |prev: u32| {
            let mut v: Vec<(u32, f32)> = Vec::new();
            for &(q, w) in weights.iter().chain(pairs.iter()) {
                for (id, p) in t.skeleton.next(crate::plan::transition_key(q, prev)) {
                    match v.iter_mut().find(|x| x.0 == id) {
                        Some(x) => x.1 += w as f32 * p,
                        None => v.push((id, w as f32 * p)),
                    }
                }
            }
            v
        };
        let n = self.conversational_samples_seen;
        let df = &self.answer_df;
        let rarity = |id: u32| crate::plan::answer_idf(df[Self::word_df_bucket(id as u64)], n) as f32;
        let (plan, end_first) = crate::plan::build_plan(votes, rarity, &t.lexicon);
        self.plan = plan;
        self.plan_end_first = end_first;
        self.plan_consumed = 0;
        self.plan_last = -1;
        self.answer_tok.reset();
        self.answer_words.clear();
        // Oracle experiment: replace the learned plan by the real answer's keywords.
        if let Some(o) = self.oracle_plan.take() {
            let last = o.len().saturating_sub(1);
            self.plan = o
                .into_iter()
                .enumerate()
                .map(|(i, w)| PlanStep { word: w, end_after: if i == last { 0.5 } else { 0.0 } })
                .collect();
            self.plan_end_first = if self.plan.is_empty() { 0.5 } else { 0.0 };
        }
    }

    /// Oracle experiment: the keywords of `answer`, chosen as in training (the rarest content
    /// words by learned answer frequency, in order), become the next plan.
    pub fn set_oracle_from_answer(&mut self, answer: &str) {
        let words = AnswerTokenizer::words_of(answer.as_bytes());
        let n = self.conversational_samples_seen;
        let df = &self.answer_df;
        let keys = crate::plan::keywords(&words, |id| crate::plan::answer_idf(df[Self::word_df_bucket(id as u64)], n));
        self.oracle_plan = Some(keys);
    }

    /// Oracle experiment: sets the plan from the answer of a `P: ... R: ...` sample.
    pub fn set_oracle_from_sample(&mut self, sample: &str) {
        match sample.find(" R: ") {
            Some(i) => self.set_oracle_from_answer(sample[i + 4..].trim_end_matches(char::from(END_OF_SAMPLE))),
            None => self.oracle_plan = None,
        }
    }

    /// True when every step of a non-empty plan has been written.
    #[inline]
    pub fn plan_used_up(&self) -> bool {
        !self.plan.is_empty() && self.plan_consumed.count_ones() as usize == self.plan.len()
    }

    /// Resets the rolling histories and segment state before reading a new, independent input.
    pub fn reset_stream_state(&mut self) {
        self.history = [b' '; HISTORY_LEN];
        self.conv_history = [b' '; CONV_HISTORY_LEN];
        self.prev_conv_history = [b' '; CONV_HISTORY_LEN];
        self.in_prompt_segment = false;
        self.in_response_segment = false;
        self.prev_in_response = false;
        self.word_len = 0;
        self.prompt_words.clear();
        self.prompt_raw_hash = RAW_PROMPT_SEED;
        self.prompt_top_word = 0;
        self.clear_plan_state();
        self.brace_depth = 0;
        self.paren_depth = 0;
        self.bracket_depth = 0;
        self.prev_byte = b' ';
        self.prev2_byte = b' ';
    }

    /// Encodes a natural language prompt into a $D = 8192$ semantic intent hypervector
    /// via circular-shifted character 3-gram and 4-gram HDC binding ($O(N \cdot D)$, zero attention).
    pub fn encode_intent_hypervector(&self, prompt: &str) -> HyperVector {
        let mut hv = HyperVector::zeros();
        let bytes: Vec<u8> = prompt
            .bytes()
            .map(|b| b.to_ascii_lowercase())
            .filter(|&b| b.is_ascii_alphanumeric() || b == b' ')
            .collect();

        if bytes.is_empty() {
            return hv;
        }

        for (idx, window) in bytes.windows(3).enumerate() {
            let b0 = &self.byte_basis[window[0] as usize];
            let b1 = &self.byte_basis[window[1] as usize];
            let b2 = &self.byte_basis[window[2] as usize];
            let trigram_hv = b0.bind_permuted(b1, 1).bind_permuted(b2, 2);
            let weight = if idx == 0 { 1.0 } else { 0.25 };
            hv.bundle_weighted(&trigram_hv, 1.0, weight);
        }
        hv
    }

    /// Updates structural delimiter balance (`{}`, `()`, `[]`) when a byte is read.
    #[inline]
    pub fn update_delimiter_depth(&mut self, b: u8) {
        match b {
            b'{' => self.brace_depth = (self.brace_depth + 1).min(32),
            b'}' => self.brace_depth = (self.brace_depth - 1).max(0),
            b'(' => self.paren_depth = (self.paren_depth + 1).min(32),
            b')' => self.paren_depth = (self.paren_depth - 1).max(0),
            b'[' => self.bracket_depth = (self.bracket_depth + 1).min(32),
            b']' => self.bracket_depth = (self.bracket_depth - 1).max(0),
            _ => {}
        }
    }

    /// Computes syntactic dissonance if `emitted_byte` violates code delimiter balance.
    #[inline]
    pub fn syntactic_dissonance_penalty(&self, emitted_byte: u8) -> f32 {
        match emitted_byte {
            b'}' if self.brace_depth <= 0 => 0.35,
            b')' if self.paren_depth <= 0 => 0.35,
            b']' if self.bracket_depth <= 0 => 0.35,
            _ => 0.0,
        }
    }

    /// **NO-DROP LAW ENFORCEMENT:**
    /// Absorbs a non-winning or discarded chaotic trajectory into the `global_inertial_field`.
    #[inline]
    pub fn absorb_discarded_state(&mut self, discarded: &HyperVector, amplitude_decay: f32) {
        let retention = 1.0 - amplitude_decay.clamp(0.0005, 0.05);
        let injection = amplitude_decay.clamp(0.0005, 0.05);
        self.global_inertial_field
            .bundle_weighted(discarded, retention, injection);
        self.absorbed_ghost_states = self.absorbed_ghost_states.wrapping_add(1);
    }

    /// Absorbs a dissonant byte basis vector directly into the `global_inertial_field` (No-Drop Law).
    #[inline]
    pub fn absorb_discarded_byte(&mut self, discarded_byte: u8, amplitude_decay: f32) {
        let retention = 1.0 - amplitude_decay.clamp(0.0005, 0.05);
        let injection = amplitude_decay.clamp(0.0005, 0.05);
        let basis_ref = &self.byte_basis[discarded_byte as usize];
        self.global_inertial_field
            .bundle_weighted(basis_ref, retention, injection);
        self.absorbed_ghost_states = self.absorbed_ghost_states.wrapping_add(1);
    }

    /// **READ PHASE ($X \to G$):**
    /// Perturbs the internal conceptual graph $G$ with an incoming byte `x`.
    pub fn read_byte(&mut self, x: u8) -> (f32, f32, usize) {
        for p in self.empirical_byte_dist.iter_mut() {
            *p *= 0.9995;
        }
        self.empirical_byte_dist[x as usize] += 0.0005;

        let byte_hv = &self.byte_basis[x as usize];
        let prev_hv = &self.byte_basis[self.prev_byte as usize];

        let digram_hv = prev_hv.bind_permuted(byte_hv, 1);
        self.ngram_trace = self.ngram_trace.bind_permuted(byte_hv, 3);
        self.ngram_trace.bundle_weighted(&digram_hv, 0.72, 0.28);

        for i in 0..HDC_DIM {
            let v = 0.62 * self.active_context.data[i]
                + 0.28 * self.ngram_trace.data[i]
                + 0.10 * self.global_inertial_field.data[i];
            self.active_context.data[i] = v / (1.0 + v.abs() * 0.35);
        }

        // Nodes compete on the context minus its running mean. Every context shares a strong
        // common direction (the inertial field, average text); without centering, the node
        // aligned with it wins every time and the other 63 never learn.
        let mut centered = HyperVector::zeros();
        for ((m, c), &x) in self
            .context_mean
            .data
            .iter_mut()
            .zip(centered.data.iter_mut())
            .zip(self.active_context.data.iter())
        {
            *m = CONTEXT_MEAN_DECAY * *m + (1.0 - CONTEXT_MEAN_DECAY) * x;
            *c = x - *m;
        }
        let ctx_ref = &centered;
        let ctx_norm = ctx_ref.norm();
        let mut best_idx = 0usize;
        let mut best_sim = f32::NEG_INFINITY;
        let mut best_biased = f32::NEG_INFINITY;
        let mut sum_sim = 0.0f32;
        let fair_share = 1.0 / NUM_CONCEPTS as f32;
        let conscience = CONCEPT_CONSCIENCE;

        for (i, node) in self.concept_nodes.iter().enumerate() {
            let s = ctx_ref.dot(node) / (ctx_norm * self.concept_norms[i]);
            sum_sim += s.abs();
            // Frequency-sensitive competition ("conscience", DeSieno 1988): a node that wins
            // more than its fair share is handicapped, so no single node takes every input.
            let biased = s + conscience * (fair_share - self.concept_tension[i]);
            if biased > best_biased {
                best_biased = biased;
                best_sim = s;
                best_idx = i;
            }
        }
        let mean_sim = sum_sim / (NUM_CONCEPTS as f32);

        let raw_novelty = (1.0 - best_sim.clamp(-1.0, 1.0)) * 0.5;
        let freq_surprise =
            (1.0 - (self.empirical_byte_dist[x as usize] * 8.0).min(0.85)).max(0.15);
        let initial_surprise = (0.55 * raw_novelty + 0.45 * freq_surprise).clamp(0.05, 1.0);

        let adapt_rate = (0.06 * initial_surprise).clamp(0.008, 0.10);
        self.concept_nodes[best_idx].bundle_weighted(&centered, 1.0 - adapt_rate, adapt_rate);
        // concept_tension = recent win frequency of each node (sums to 1 over the nodes).
        for (i, t) in self.concept_tension.iter_mut().enumerate() {
            *t = 0.999 * *t + if i == best_idx { 0.001 } else { 0.0 };
        }
        self.concept_wins[best_idx] += 1;
        self.concept_norms[best_idx] = self.concept_nodes[best_idx].norm();
        self.last_concept = best_idx;

        let post_sim = centered.dot(&self.concept_nodes[best_idx])
            / (ctx_norm * self.concept_norms[best_idx]);
        let delta_sim = (post_sim - best_sim).max(0.0);
        let cluster_separation = (post_sim - mean_sim).max(0.0);
        let compression_gain = (delta_sim * 8.0 + cluster_separation * 1.4).clamp(0.05, 1.0);

        // Fold the displaced residual into the No-Drop inertial field
        let node_ref = &self.concept_nodes[best_idx];
        let retention = 0.996f32;
        let injection = 0.004f32;
        for i in 0..HDC_DIM {
            let res_i = centered.data[i] - node_ref.data[i];
            let v = self.global_inertial_field.data[i] * retention + res_i * injection;
            self.global_inertial_field.data[i] = v / (1.0 + v.abs() * 0.35);
        }
        self.absorbed_ghost_states = self.absorbed_ghost_states.wrapping_add(1);

        // Snapshot pre-read 384-bit conversational context & segment state for causal plasticity
        let raw_prev1 = self.prev_byte;
        self.prev_conv_history = self.conv_history;
        self.prev_in_response = self.in_response_segment;
        self.update_conversational_topic_state(raw_prev1, x);

        // Advance rolling 12-byte history
        self.history.copy_within(1..HISTORY_LEN, 0);
        self.history[HISTORY_LEN - 1] = x;

        // Code delimiters never carry over between independent samples
        if x == END_OF_SAMPLE {
            self.brace_depth = 0;
            self.paren_depth = 0;
            self.bracket_depth = 0;
        }

        self.prev2_byte = self.history[HISTORY_LEN - 2];
        self.prev_byte = x;
        self.update_delimiter_depth(x);
        self.total_steps_trained = self.total_steps_trained.wrapping_add(1);

        (initial_surprise, compression_gain, best_idx)
    }

    /// Simulates reading a candidate byte `candidate_x` WITHOUT mutating persistent history.
    pub fn probe_hypothetical_read(&self, prev_b: u8, candidate_x: u8) -> HyperVector {
        let byte_hv = &self.byte_basis[candidate_x as usize];
        let prev_hv = &self.byte_basis[prev_b as usize];
        let digram_hv = prev_hv.bind_permuted(byte_hv, 1);
        let mut hyp_ngram = self.ngram_trace.bind_permuted(byte_hv, 3);
        hyp_ngram.bundle_weighted(&digram_hv, 0.72, 0.28);

        let mut hyp_ctx = HyperVector::zeros();
        for i in 0..HDC_DIM {
            let v = 0.62 * self.active_context.data[i]
                + 0.28 * hyp_ngram.data[i]
                + 0.10 * self.global_inertial_field.data[i];
            hyp_ctx.data[i] = v / (1.0 + v.abs() * 0.35);
        }
        hyp_ctx
    }

    /// Computes, for every candidate next byte, the score of each prediction component
    /// (see [`COMPONENT_NAMES`]): the HDC state readout, the log-probability given by each of
    /// the seven context horizons and by the per-word bridge, syntax balance and habituation.
    /// An unseen context gives the same value to every byte, so it adds no information.
    pub fn component_scores(
        &self,
        state: &HyperVector,
        prompt_anchor: &HyperVector,
        history: &[u8; HISTORY_LEN],
    ) -> ComponentScores {
        let mut c = [[0.0f32; BYTE_VOCAB]; NUM_COMPONENTS];
        let prev1 = history[HISTORY_LEN - 1];

        // Context tables: start loading every sparse set, then read them.
        let keys = Self::context_keys(history, &self.conv_history);
        let t = &*self.tables;
        t.o4.prefetch(keys[2]);
        t.o7.prefetch(keys[3]);
        t.o12.prefetch(keys[4]);
        t.o24.prefetch(keys[5]);
        t.o48.prefetch(keys[6]);
        t.o1.log_probs(keys[0] as usize, &mut c[1]);
        t.o2.log_probs(keys[1] as usize, &mut c[2]);
        let conf = [
            t.o4.log_probs(keys[2], &mut c[3]),
            t.o7.log_probs(keys[3], &mut c[4]),
            t.o12.log_probs(keys[4], &mut c[5]),
            t.o24.log_probs(keys[5], &mut c[6]),
            t.o48.log_probs(keys[6], &mut c[7]),
        ];
        let hits = conf.map(|x| x > 0);
        let longest = hits.iter().rposition(|&h| h).map_or(0, |i| i + 1);
        let order_set = 2 * longest + self.in_response_segment as usize;
        let longest_conf = if longest == 0 { 0 } else { conf[longest - 1] as usize - 1 };
        let conf_set = order_set * 5 + longest_conf;

        // Per-word bridge: each prompt word that has been seen with the current answer
        // context (last BRIDGE_CONTEXT_BYTES bytes) predicts the next byte; the predictions
        // are averaged with the words' learned rarity as weight. Words whose (word, context)
        // key is not in the table add nothing; if no word has it, the bridge is uniform.
        let weights = if self.in_response_segment {
            self.prompt_word_weights()
        } else {
            Vec::new()
        };
        let mut bridge_hit = false;
        let mut hits6 = [hits[0], hits[1], hits[2], hits[3], hits[4], false, false, false, false];
        if !weights.is_empty() {
            let ctx = Self::bridge_context_hash(history);
            let mut mix = [0.0f32; BYTE_VOCAB];
            let mut weight_hit = 0.0f32;
            for (w, weight) in weights {
                if t.bridge.add_probs(Self::bridge_key(w, ctx), weight as f32, &mut mix) {
                    weight_hit += weight as f32;
                }
            }
            if weight_hit > 0.0 {
                bridge_hit = true;
                hits6[5] = true;
                for b in 0..BYTE_VOCAB {
                    c[8][b] = (mix[b] / weight_hit).max(1e-12).ln();
                }
            }
        }
        if !bridge_hit {
            c[8] = [-(BYTE_VOCAB as f32).ln(); BYTE_VOCAB];
        }

        // Word model: two previous words, and previous word + the question's rarest word.
        let topic = if self.in_response_segment { self.prompt_top_word } else { 0 };
        let (kw2, kwq) = Self::word_keys(&self.conv_history, topic);
        hits6[6] = t.w2.log_probs(kw2, &mut c[11]) > 0;
        if topic != 0 {
            hits6[7] = t.wq.log_probs(kwq, &mut c[12]) > 0;
        } else {
            c[12] = [-(BYTE_VOCAB as f32).ln(); BYTE_VOCAB];
        }

        // Bridge by pairs of the question's rarest words.
        c[13] = [-(BYTE_VOCAB as f32).ln(); BYTE_VOCAB];
        if self.in_response_segment && !self.prompt_pairs.is_empty() {
            let ctx = Self::bridge_context_hash(history);
            let mut mix = [0.0f32; BYTE_VOCAB];
            let mut weight_hit = 0.0f32;
            for &(pair, weight) in &self.prompt_pairs {
                if t.b2.add_probs(Self::bridge_key(pair, ctx), weight as f32, &mut mix) {
                    weight_hit += weight as f32;
                }
            }
            if weight_hit > 0.0 {
                hits6[8] = true;
                for b in 0..BYTE_VOCAB {
                    c[13][b] = (mix[b] / weight_hit).max(1e-12).ln();
                }
            }
        }

        // Plan: push the bytes that continue the next (up to 2) unwritten target words, and
        // the probability of ending the answer after the last written target.
        let uniform = -(BYTE_VOCAB as f32).ln();
        c[14] = [uniform; BYTE_VOCAB];
        c[15] = [uniform; BYTE_VOCAB];
        let has_plan = self.in_response_segment && !self.plan.is_empty();
        if has_plan {
            let partial = self.answer_tok.partial();
            let at_boundary = partial.is_empty() && !AnswerTokenizer::is_letter(prev1);
            let mut mass = [0.0f32; BYTE_VOCAB];
            let mut any = false;
            let targets = (0..self.plan.len()).filter(|&i| self.plan_consumed & (1 << i) == 0).take(2);
            for (rank, i) in targets.enumerate() {
                let w = &self.plan[i].word;
                let spelling = &w.bytes[..w.len as usize];
                if spelling.len() > partial.len()
                    && spelling.starts_with(partial)
                    && (!partial.is_empty() || at_boundary)
                {
                    let share = if rank == 0 { 2.0 / 3.0 } else { 1.0 / 3.0 };
                    let next = spelling[partial.len()];
                    if partial.is_empty() && next.is_ascii_lowercase() {
                        mass[next as usize] += share * 0.5;
                        mass[next.to_ascii_uppercase() as usize] += share * 0.5;
                    } else {
                        mass[next as usize] += share;
                    }
                    any = true;
                }
            }
            if any {
                let total: f32 = mass.iter().sum();
                for b in 0..BYTE_VOCAB {
                    c[14][b] = (0.5 * mass[b] / total + 0.5 / BYTE_VOCAB as f32).ln();
                }
            }
            let p_end = if self.plan_last < 0 {
                self.plan_end_first
            } else if self.plan_used_up() {
                self.plan.last().map_or(0.5, |s| s.end_after)
            } else {
                self.plan[self.plan_last as usize].end_after
            }
            .clamp(1e-4, 1.0 - 1e-4);
            for b in 0..BYTE_VOCAB {
                c[15][b] = ((1.0 - p_end) / (BYTE_VOCAB - 1) as f32).ln();
            }
            c[15][END_OF_SAMPLE as usize] = p_end.ln();
        }
        let plan_state = if !has_plan {
            0
        } else if self.plan_used_up() {
            2
        } else if bridge_hit {
            1
        } else {
            3
        };
        let plan_set = conf_set * 4 + plan_state;

        let brace_d = self.brace_depth;
        let paren_d = self.paren_depth;
        let bracket_d = self.bracket_depth;

        // HDC readout input 0.7*state + 0.3*anchor, split by phase (d & 7) so that every
        // byte row is a contiguous dot product: phase[r][k] = input[r + 8k].
        let mut phase = [[0.0f32; PROJ_DIM]; 8];
        for (d, (&s, &a)) in state.data.iter().zip(prompt_anchor.data.iter()).enumerate() {
            phase[d & 7][d >> 3] = 0.70 * s + 0.30 * a;
        }

        for b in 0..BYTE_VOCAB {
            let row = &self.write_projection[b * PROJ_DIM..(b + 1) * PROJ_DIM];
            c[0][b] = dot_f32(row, &phase[b & 7]) / 32.0;
            c[9][b] = match b as u8 {
                b'}' if brace_d <= 0 => -1.5,
                b')' if paren_d <= 0 => -1.5,
                b']' if bracket_d <= 0 => -1.5,
                b'}' if brace_d > 0 && prev1 == b';' => 0.35,
                b')' if paren_d > 0 => 0.20,
                _ => 0.0,
            };
            c[10][b] = (self.empirical_byte_dist[b] * 3.6).min(0.90);
        }
        ComponentScores { c, order_set, conf_set, plan_set, hits: hits6 }
    }

    /// Combines component scores with a weight vector into 256 byte potentials.
    pub fn mix_components(
        scores: &ComponentScores,
        weights: &[f32; NUM_COMPONENTS],
    ) -> [f32; BYTE_VOCAB] {
        let mut potentials = [0.0f32; BYTE_VOCAB];
        for (comp, &w) in scores.c.iter().zip(weights.iter()) {
            if w == 0.0 {
                continue;
            }
            for (p, &v) in potentials.iter_mut().zip(comp.iter()) {
                *p += w * v;
            }
        }
        potentials
    }

    /// Index of the mixing vector for these scores.
    fn mix_set(&self, scores: &ComponentScores) -> usize {
        match self.mixer_mode {
            MixerMode::Concepto => self.last_concept,
            MixerMode::Orden => scores.order_set,
            MixerMode::Confianza => scores.conf_set,
            MixerMode::Plan => scores.plan_set,
            _ => 0,
        }
    }

    /// Mixing weights in use for these scores.
    pub fn active_mix(&self, scores: &ComponentScores) -> [f32; NUM_COMPONENTS] {
        let mut w = match self.mixer_mode {
            MixerMode::Fija => DEFAULT_MIX,
            _ => self.mix_sets[self.mix_set(scores)],
        };
        for (x, &off) in w.iter_mut().zip(self.disabled_components.iter()) {
            if off {
                *x = 0.0;
            }
        }
        w
    }

    /// Online mixer update (single-layer, local; no gradient flows anywhere else):
    /// softmax(potentials) is the predicted distribution, and each weight moves toward the
    /// components that scored the true byte higher than they scored on average.
    /// The step is normalized by the size of that difference so the rate does not depend
    /// on the scale of the tables.
    pub fn update_mixer(
        &mut self,
        scores: &ComponentScores,
        potentials: &[f32; BYTE_VOCAB],
        target: u8,
    ) {
        if self.mixer_mode == MixerMode::Fija || !self.learning_enabled {
            return;
        }
        let max = potentials.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
        let mut probs = [0.0f32; BYTE_VOCAB];
        let mut total = 0.0f32;
        for (p, &v) in probs.iter_mut().zip(potentials.iter()) {
            *p = (v - max).exp();
            total += *p;
        }
        let mut grad = [0.0f32; NUM_COMPONENTS];
        let mut norm = 1.0f32;
        for (i, comp) in scores.c.iter().enumerate() {
            let expected: f32 = comp.iter().zip(probs.iter()).map(|(c, p)| c * p).sum::<f32>() / total;
            grad[i] = comp[target as usize] - expected;
            norm += grad[i] * grad[i];
        }
        let set = self.mix_set(scores);
        let step = self.mixer_lr / norm;
        for (w, g) in self.mix_sets[set].iter_mut().zip(grad.iter()) {
            *w = (*w + step * g).clamp(-20.0, 20.0);
        }
    }

    /// Projects the HDC state, prompt anchor and rolling histories into 256 byte potentials
    /// using the mixing weights of the current context.
    pub fn project_state_open_ended(
        &self,
        state: &HyperVector,
        prompt_anchor: &HyperVector,
        history: &[u8; HISTORY_LEN],
    ) -> [f32; BYTE_VOCAB] {
        let scores = self.component_scores(state, prompt_anchor, history);
        Self::mix_components(&scores, &self.active_mix(&scores))
    }

    /// Projects an HDC state vector ($D = 8192$) and rolling 12-byte history into 256 byte-channel resonances.
    pub fn project_state_with_history(
        &self,
        state: &HyperVector,
        history: &[u8; HISTORY_LEN],
    ) -> [f32; BYTE_VOCAB] {
        self.project_state_open_ended(state, &self.global_inertial_field, history)
    }

    /// Wrapper for projecting with `(prev2, prev1)` using current rolling history.
    pub fn project_state_to_byte_potentials(
        &self,
        state: &HyperVector,
        prev2: u8,
        prev1: u8,
    ) -> [f32; BYTE_VOCAB] {
        let mut h = self.history;
        h[HISTORY_LEN - 2] = prev2;
        h[HISTORY_LEN - 1] = prev1;
        self.project_state_open_ended(state, &self.global_inertial_field, &h)
    }

    /// Executes a `candle_core::Tensor` resonance check between the active context and the 64 concept nodes
    /// on the configured `Device`.
    pub fn compute_tensor_concept_energy(&self) -> Result<f32> {
        let mut flat_concepts = Vec::with_capacity(NUM_CONCEPTS * 256);
        for node in &self.concept_nodes {
            flat_concepts.extend_from_slice(&node.data[..256]);
        }
        let concepts_tensor = Tensor::from_vec(flat_concepts, (NUM_CONCEPTS, 256), &self.device)?;
        let ctx_tensor =
            Tensor::from_slice(&self.active_context.data[..256], (256, 1), &self.device)?;
        let resonance = concepts_tensor.matmul(&ctx_tensor)?;
        let energy = resonance.sqr()?.mean_all()?.to_scalar::<f32>()?;
        Ok(energy.sqrt())
    }

    /// Applies local plastic weight updates (Zero Backprop) across the HDC projection, the
    /// lexical horizons (1B, 2B, 4B, 7B, 12B, 24B, 48B) and the per-word conversational bridge.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_local_plasticity_full(
        &mut self,
        pre_history: &[u8; HISTORY_LEN],
        target_byte: u8,
        emitted_byte: u8,
        state: &HyperVector,
        plastic_gain: f32,
        friction_loss: f32,
    ) {

        let freq_norm =
            (1.0 / (self.empirical_byte_dist[target_byte as usize] * 25.0 + 0.25).sqrt())
                .clamp(0.45, 1.85);
        let lr = (0.045 * plastic_gain * freq_norm).clamp(0.003, 0.16);
        let anti_lr = (0.035 * friction_loss).clamp(0.0, 0.12);

        let t_phase = (target_byte as usize) & 7;
        let target_row = &mut self.write_projection
            [(target_byte as usize) * PROJ_DIM..(target_byte as usize + 1) * PROJ_DIM];
        for (k, w) in target_row.iter_mut().enumerate() {
            let s = state.data[t_phase + 8 * k];
            *w = (*w + lr * s * 0.14).clamp(-2.0, 2.0);
        }

        if emitted_byte != target_byte {
            let e_phase = (emitted_byte as usize) & 7;
            let emitted_row = &mut self.write_projection
                [(emitted_byte as usize) * PROJ_DIM..(emitted_byte as usize + 1) * PROJ_DIM];
            for (k, w) in emitted_row.iter_mut().enumerate() {
                let s = state.data[e_phase + 8 * k];
                *w = (*w - anti_lr * s * 0.08).clamp(-2.0, 2.0);
            }
            self.absorb_discarded_byte(emitted_byte, 0.002);
        }

        // Context tables are counts: the true byte gains `amount` (scaled by the vital forces
        // through `plastic_gain`); with friction, the wrongly emitted byte loses a share of it.
        let amount = plastic_gain.clamp(0.1, 2.5);
        let penalty = if emitted_byte != target_byte {
            0.5 * friction_loss * amount
        } else {
            0.0
        };
        let keys = Self::context_keys(pre_history, &self.prev_conv_history);
        const TABLES: [usize; 7] = [T_O1, T_O2, T_O4, T_O7, T_O12, T_O24, T_O48];
        for (&t, &key) in TABLES.iter().zip(keys.iter()) {
            self.learn(t, key, target_byte, amount);
            if penalty > 0.0 {
                self.learn(t, key, emitted_byte, -penalty);
            }
        }

        // Bridge by pairs of the question's rarest words.
        if self.prev_in_response && !self.prompt_pairs.is_empty() {
            let ctx = Self::bridge_context_hash(pre_history);
            for i in 0..self.prompt_pairs.len() {
                let key = Self::bridge_key(self.prompt_pairs[i].0, ctx);
                self.learn(T_B2, key, target_byte, amount);
                if penalty > 0.0 {
                    self.learn(T_B2, key, emitted_byte, -penalty);
                }
            }
        }

        // Word model.
        let topic = if self.prev_in_response { self.prompt_top_word } else { 0 };
        let (kw2, kwq) = Self::word_keys(&self.prev_conv_history, topic);
        self.learn(T_W2, kw2, target_byte, amount);
        if penalty > 0.0 {
            self.learn(T_W2, kw2, emitted_byte, -penalty);
        }
        if topic != 0 {
            self.learn(T_WQ, kwq, target_byte, amount);
            if penalty > 0.0 {
                self.learn(T_WQ, kwq, emitted_byte, -penalty);
            }
        }

        // Per-word conversational bridge, only while reading an answer (`R: ...`).
        // Each prompt word learns which byte follows the current answer context.
        if self.prev_in_response && !self.prompt_words.is_empty() {
            let ctx = Self::bridge_context_hash(pre_history);
            for i in 0..self.prompt_words.len() {
                let key = Self::bridge_key(self.prompt_words[i], ctx);
                self.learn(T_BRIDGE, key, target_byte, amount);
                if penalty > 0.0 {
                    self.learn(T_BRIDGE, key, emitted_byte, -penalty);
                }
            }
        }
    }

    /// Saves the complete `HdcMemory` brain state atomically to disk.
    pub fn save_checkpoint(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp_path = path.with_extension("bin.tmp");
        {
            let file = File::create(&tmp_path)
                .with_context(|| format!("Failed to create checkpoint temp file {:?}", tmp_path))?;
            let mut w = BufWriter::with_capacity(1024 * 1024, file);

            w.write_all(CHECKPOINT_MAGIC)?;
            w.write_all(&self.total_steps_trained.to_le_bytes())?;
            w.write_all(&self.absorbed_ghost_states.to_le_bytes())?;
            w.write_all(&self.history)?;
            write_f32_slice(&mut w, &self.global_inertial_field.data)?;
            write_f32_slice(&mut w, &self.active_context.data)?;
            write_f32_slice(&mut w, &self.ngram_trace.data)?;
            for node in &self.concept_nodes {
                write_f32_slice(&mut w, &node.data)?;
            }
            write_f32_slice(&mut w, &self.concept_tension)?;
            write_f32_slice(&mut w, &self.empirical_byte_dist)?;
            write_f32_slice(&mut w, &self.write_projection)?;
            w.write_all(&self.conv_history)?;
            self.tables.write_to(&mut w)?;
            write_f32_slice(&mut w, &self.word_df)?;
            w.write_all(&self.conversational_samples_seen.to_le_bytes())?;
            w.write_all(&[self.mixer_mode.to_byte()])?;
            w.write_all(&self.mixer_lr.to_le_bytes())?;
            for set in &self.mix_sets[..NUM_CONCEPTS] {
                write_f32_slice(&mut w, &set[..LEGACY_COMPONENTS])?;
            }
            write_f32_slice(&mut w, &self.context_mean.data)?;
            // Optional block (brains saved before the word model end above): the mixing
            // weights of the newer components, then the word tables.
            w.write_all(WORD_BLOCK_MAGIC)?;
            for set in &self.mix_sets[..NUM_CONCEPTS] {
                write_f32_slice(&mut w, &set[LEGACY_COMPONENTS..WORD_COMPONENTS_END])?;
            }
            self.tables.write_word_tables(&mut w)?;
            // Second optional block: the plan (newer mixing weights, the extra mixing vectors,
            // the pair bridge, the skeleton, the lexicon and the answer-word frequencies).
            w.write_all(PLAN_BLOCK_MAGIC)?;
            for set in &self.mix_sets[..NUM_CONCEPTS] {
                write_f32_slice(&mut w, &set[WORD_COMPONENTS_END..])?;
            }
            w.write_all(&((self.mix_sets.len() - NUM_CONCEPTS) as u32).to_le_bytes())?;
            for set in &self.mix_sets[NUM_CONCEPTS..] {
                write_f32_slice(&mut w, set)?;
            }
            self.tables.write_plan_tables(&mut w)?;
            write_f32_slice(&mut w, &self.answer_df)?;
            w.flush()?;
        }
        fs::rename(&tmp_path, path)
            .with_context(|| format!("Failed to finalize checkpoint file {:?}", path))?;
        Ok(())
    }

    /// Reads only the header of a checkpoint: `(bytes trained, absorbed ghost states)`.
    pub fn read_checkpoint_header(path: &Path) -> Result<(u64, u64)> {
        let mut r = BufReader::new(
            File::open(path).with_context(|| format!("No se pudo abrir {:?}", path))?,
        );
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != CHECKPOINT_MAGIC {
            anyhow::bail!(
                "{:?} no es un cerebro LOGOS_V6 (formato antiguo: entrena de nuevo con --desde-cero)",
                path
            );
        }
        let mut buf = [0u8; 8];
        r.read_exact(&mut buf)?;
        let steps = u64::from_le_bytes(buf);
        r.read_exact(&mut buf)?;
        Ok((steps, u64::from_le_bytes(buf)))
    }

    /// Loads a `LOGOS_V6` brain checkpoint. Older formats are rejected: V2 had position-indexed
    /// tables, V3/V4 stored capped scores instead of counts, and V5 had dense hashed tables
    /// with other keys, so they cannot be converted.
    pub fn load_checkpoint(&mut self, path: &Path) -> Result<()> {
        let file = File::open(path)
            .with_context(|| format!("No se pudo abrir el cerebro {:?}", path))?;
        let mut r = BufReader::with_capacity(1024 * 1024, file);

        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != CHECKPOINT_MAGIC {
            anyhow::bail!(
                "{:?} usa un formato antiguo ({}): las tablas de contexto cambiaron (V6: tablas \
                 dispersas). Entrena de nuevo con `logos entrenar --desde-cero`",
                path,
                String::from_utf8_lossy(&magic)
            );
        }

        let mut u64_buf = [0u8; 8];
        r.read_exact(&mut u64_buf)?;
        self.total_steps_trained = u64::from_le_bytes(u64_buf);
        r.read_exact(&mut u64_buf)?;
        self.absorbed_ghost_states = u64::from_le_bytes(u64_buf);

        r.read_exact(&mut self.history)?;
        self.prev2_byte = self.history[HISTORY_LEN - 2];
        self.prev_byte = self.history[HISTORY_LEN - 1];

        read_f32_slice(&mut r, &mut self.global_inertial_field.data)?;
        read_f32_slice(&mut r, &mut self.active_context.data)?;
        read_f32_slice(&mut r, &mut self.ngram_trace.data)?;
        for node in &mut self.concept_nodes {
            read_f32_slice(&mut r, &mut node.data)?;
        }
        read_f32_slice(&mut r, &mut self.concept_tension)?;
        for (n, node) in self.concept_norms.iter_mut().zip(self.concept_nodes.iter()) {
            *n = node.norm();
        }
        read_f32_slice(&mut r, &mut self.empirical_byte_dist)?;
        read_f32_slice(&mut r, &mut self.write_projection)?;
        r.read_exact(&mut self.conv_history)?;
        Arc::get_mut(&mut self.tables)
            .context("no se puede cargar un cerebro mientras sus tablas están compartidas")?
            .read_from(&mut r)?;
        read_f32_slice(&mut r, &mut self.word_df)?;
        r.read_exact(&mut u64_buf)?;
        self.conversational_samples_seen = f64::from_le_bytes(u64_buf);
        let mut mode = [0u8; 1];
        r.read_exact(&mut mode)?;
        self.mixer_mode = MixerMode::from_byte(mode[0]);
        let mut lr = [0u8; 4];
        r.read_exact(&mut lr)?;
        self.mixer_lr = f32::from_le_bytes(lr);
        for set in self.mix_sets.iter_mut() {
            *set = DEFAULT_MIX;
        }
        for set in self.mix_sets[..NUM_CONCEPTS].iter_mut() {
            read_f32_slice(&mut r, &mut set[..LEGACY_COMPONENTS])?;
        }
        read_f32_slice(&mut r, &mut self.context_mean.data)?;
        let mut magic = [0u8; 4];
        if r.read_exact(&mut magic).is_ok() && &magic == WORD_BLOCK_MAGIC {
            for set in self.mix_sets[..NUM_CONCEPTS].iter_mut() {
                read_f32_slice(&mut r, &mut set[LEGACY_COMPONENTS..WORD_COMPONENTS_END])?;
            }
            Arc::get_mut(&mut self.tables)
                .context("no se puede cargar un cerebro mientras sus tablas están compartidas")?
                .read_word_tables(&mut r)?;
            if r.read_exact(&mut magic).is_ok() && &magic == PLAN_BLOCK_MAGIC {
                for set in self.mix_sets[..NUM_CONCEPTS].iter_mut() {
                    read_f32_slice(&mut r, &mut set[WORD_COMPONENTS_END..])?;
                }
                let mut n = [0u8; 4];
                r.read_exact(&mut n)?;
                for i in 0..u32::from_le_bytes(n) as usize {
                    let mut set = [0.0f32; NUM_COMPONENTS];
                    read_f32_slice(&mut r, &mut set)?;
                    if let Some(slot) = self.mix_sets.get_mut(NUM_CONCEPTS + i) {
                        *slot = set;
                    }
                }
                Arc::get_mut(&mut self.tables)
                    .context("no se puede cargar un cerebro mientras sus tablas están compartidas")?
                    .read_plan_tables(&mut r)?;
                read_f32_slice(&mut r, &mut self.answer_df)?;
            }
        }
        Ok(())
    }
}

/// Multi-stream training support: several workers learn from different samples on their own
/// copy of the memory, then their learning is merged back into one brain.
impl HdcMemory {
    /// Merges what `workers` learned since each of them was a copy of `self`.
    /// - Additive tables (context sketches, bridge, projection, word counts): the sum of every
    ///   worker's change, as if all their updates had happened here.
    /// - Gradient-learned mixer, prototypes and running averages (mixer weights, concept nodes,
    ///   context mean, inertial field, win frequencies, byte distribution): the mean change.
    /// - Counters: the sum of the increments.
    ///
    /// Only learned parts are touched; per-stream state (histories, segment flags) is not.
    pub fn merge_learning(&mut self, workers: &[&HdcMemory]) {
        if workers.is_empty() {
            return;
        }
        let n = workers.len() as f32;

        macro_rules! sum_table {
            ($field:ident, $lo:expr, $hi:expr) => {{
                let others: Vec<&[f32]> = workers.iter().map(|w| w.$field.as_slice()).collect();
                merge_slices(&mut self.$field, &others, 1.0, $lo, $hi);
            }};
        }
        sum_table!(write_projection, -2.0, 2.0);
        sum_table!(word_df, 0.0, f32::MAX);
        sum_table!(answer_df, 0.0, f32::MAX);

        let mean = 1.0 / n;
        // The mixer is learned by gradient: every worker pushes from the same starting point in
        // roughly the same direction, so summing would take an N-times larger step (measured:
        // it diverged, 8.65 BPB). Its changes are averaged instead (model averaging).
        for s in 0..self.mix_sets.len() {
            let others: Vec<&[f32]> = workers.iter().map(|w| w.mix_sets[s].as_slice()).collect();
            merge_slices(&mut self.mix_sets[s], &others, mean, -20.0, 20.0);
        }

        for c in 0..self.concept_nodes.len() {
            let others: Vec<&[f32]> =
                workers.iter().map(|w| w.concept_nodes[c].data.as_slice()).collect();
            merge_slices(&mut self.concept_nodes[c].data, &others, mean, f32::MIN, f32::MAX);
        }
        for (n_out, node) in self.concept_norms.iter_mut().zip(self.concept_nodes.iter()) {
            *n_out = node.norm();
        }
        let others: Vec<&[f32]> = workers.iter().map(|w| w.context_mean.data.as_slice()).collect();
        merge_slices(&mut self.context_mean.data, &others, mean, f32::MIN, f32::MAX);
        let others: Vec<&[f32]> =
            workers.iter().map(|w| w.global_inertial_field.data.as_slice()).collect();
        merge_slices(&mut self.global_inertial_field.data, &others, mean, f32::MIN, f32::MAX);
        let others: Vec<&[f32]> = workers.iter().map(|w| w.concept_tension.as_slice()).collect();
        merge_slices(&mut self.concept_tension, &others, mean, 0.0, 1.0);
        let others: Vec<&[f32]> = workers.iter().map(|w| w.empirical_byte_dist.as_slice()).collect();
        merge_slices(&mut self.empirical_byte_dist, &others, mean, 0.0, 1.0);

        let base_samples = self.conversational_samples_seen;
        let base_steps = self.total_steps_trained;
        let base_ghosts = self.absorbed_ghost_states;
        let base_wins = self.concept_wins;
        for w in workers {
            self.conversational_samples_seen += w.conversational_samples_seen - base_samples;
            self.total_steps_trained = self
                .total_steps_trained
                .wrapping_add(w.total_steps_trained.wrapping_sub(base_steps));
            self.absorbed_ghost_states = self
                .absorbed_ghost_states
                .wrapping_add(w.absorbed_ghost_states.wrapping_sub(base_ghosts));
            for (k, wins) in self.concept_wins.iter_mut().enumerate() {
                *wins += w.concept_wins[k] - base_wins[k];
            }
        }
    }

    /// Takes over the stream state of `src` (context, n-gram trace, histories, segment state),
    /// so a saved brain continues from a real stream position.
    pub fn adopt_stream_state(&mut self, src: &HdcMemory) {
        self.active_context.data.copy_from_slice(&src.active_context.data);
        self.ngram_trace.data.copy_from_slice(&src.ngram_trace.data);
        self.history = src.history;
        self.conv_history = src.conv_history;
        self.prev_conv_history = src.prev_conv_history;
        self.in_prompt_segment = src.in_prompt_segment;
        self.in_response_segment = src.in_response_segment;
        self.prev_in_response = src.prev_in_response;
        self.word_buf = src.word_buf;
        self.word_len = src.word_len;
        self.prompt_words.clone_from(&src.prompt_words);
        self.prompt_raw_hash = src.prompt_raw_hash;
        self.prompt_top_word = src.prompt_top_word;
        self.prompt_pairs.clone_from(&src.prompt_pairs);
        self.answer_tok = src.answer_tok.clone();
        self.answer_words.clone_from(&src.answer_words);
        self.plan.clone_from(&src.plan);
        self.plan_end_first = src.plan_end_first;
        self.plan_consumed = src.plan_consumed;
        self.plan_last = src.plan_last;
        self.brace_depth = src.brace_depth;
        self.paren_depth = src.paren_depth;
        self.bracket_depth = src.bracket_depth;
        self.prev_byte = src.prev_byte;
        self.prev2_byte = src.prev2_byte;
        self.last_concept = src.last_concept;
    }

    /// Copies every learned part from `src` except the context tables (shared through
    /// [`HdcMemory::tables`]), keeping this memory's own stream state.
    pub fn copy_learning_from(&mut self, src: &HdcMemory) {
        self.write_projection.copy_from_slice(&src.write_projection);
        self.word_df.copy_from_slice(&src.word_df);
        self.answer_df.copy_from_slice(&src.answer_df);
        self.mix_sets.clone_from(&src.mix_sets);
        for (dst, s) in self.concept_nodes.iter_mut().zip(src.concept_nodes.iter()) {
            dst.data.copy_from_slice(&s.data);
        }
        self.concept_norms = src.concept_norms;
        self.concept_tension = src.concept_tension;
        self.concept_wins = src.concept_wins;
        self.context_mean.data.copy_from_slice(&src.context_mean.data);
        self.global_inertial_field
            .data
            .copy_from_slice(&src.global_inertial_field.data);
        self.empirical_byte_dist = src.empirical_byte_dist;
        self.conversational_samples_seen = src.conversational_samples_seen;
        self.total_steps_trained = src.total_steps_trained;
        self.absorbed_ghost_states = src.absorbed_ghost_states;
    }
}

/// `base[i] += scale * Σ_k (others[k][i] - base[i])`, clamped to `[lo, hi]`. Runs in parallel
/// over chunks; the sum over workers is always in the same order, so results are deterministic.
fn merge_slices(base: &mut [f32], others: &[&[f32]], scale: f32, lo: f32, hi: f32) {
    const CHUNK: usize = 1 << 16;
    base.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, chunk)| {
        let off = ci * CHUNK;
        for (j, b) in chunk.iter_mut().enumerate() {
            let b0 = *b;
            let mut delta = 0.0f32;
            for o in others {
                delta += o[off + j] - b0;
            }
            *b = (b0 + scale * delta).clamp(lo, hi);
        }
    });
}

/// Spanish and English grammatical function words and courtesy formulas. They carry no
/// topic, so they are not used as bridge keys. Content words (verbs, nouns, ...) are kept
/// and weighted by their learned rarity instead of being filtered by hand.
#[inline]
pub(crate) fn is_function_word(w: &[u8]) -> bool {
    matches!(
        w,
        // Spanish: articles, prepositions, pronouns, conjunctions, auxiliaries, question words
        b"de" | b"la" | b"el" | b"en" | b"un" | b"es" | b"al" | b"lo" | b"se" | b"su"
            | b"sus" | b"mi" | b"mis" | b"tu" | b"tus" | b"si" | b"no" | b"ya" | b"me"
            | b"te" | b"le" | b"les" | b"nos" | b"ni" | b"yo" | b"que" | b"cual" | b"cuales"
            | b"como" | b"donde" | b"cuando" | b"quien" | b"cuanto" | b"por" | b"para"
            | b"con" | b"una" | b"uno" | b"unos" | b"unas" | b"los" | b"las" | b"del"
            | b"son" | b"fue" | b"era" | b"hay" | b"mas" | b"muy" | b"pero" | b"sin"
            | b"sobre" | b"entre" | b"hasta" | b"desde" | b"este" | b"esta" | b"estos"
            | b"estas" | b"ese" | b"esa" | b"eso" | b"esos" | b"esas" | b"ha" | b"he"
            // Spanish courtesy formulas
            | b"hola" | b"favor" | b"puedes" | b"podrias" | b"quiero" | b"necesito"
            | b"gracias" | b"porfa"
            // English
            | b"in" | b"on" | b"at" | b"to" | b"of" | b"is" | b"it" | b"as" | b"be"
            | b"by" | b"or" | b"an" | b"do" | b"if" | b"my" | b"so" | b"up" | b"we"
            | b"what" | b"which" | b"where" | b"when" | b"who" | b"how" | b"why" | b"the"
            | b"and" | b"for" | b"with" | b"from" | b"that" | b"this" | b"are" | b"was"
            | b"were" | b"have" | b"has" | b"had" | b"can" | b"could" | b"would"
            | b"should" | b"please" | b"hello" | b"hi" | b"you" | b"your"
    )
}

fn write_f32_slice<W: Write>(w: &mut W, slice: &[f32]) -> std::io::Result<()> {
    let byte_len = std::mem::size_of_val(slice);
    let byte_slice = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, byte_len) };
    w.write_all(byte_slice)
}

fn read_f32_slice<R: Read>(r: &mut R, slice: &mut [f32]) -> std::io::Result<()> {
    let byte_len = std::mem::size_of_val(slice);
    let byte_slice =
        unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr() as *mut u8, byte_len) };
    r.read_exact(byte_slice)
}
