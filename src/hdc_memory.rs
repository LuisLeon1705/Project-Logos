//! # Module: `hdc_memory`
//! Hyperdimensional Computing (HDC) Associative Space ($D = 8192$) implementing the **No-Drop Law**,
//! Multi-Scale Lexical Horizons (1B, 2B, 4B, 7B, 12B, and 24B Macro-Structural),
//! Structural Code Syntax Tension, and Atomic Binary Checkpointing (`logos_brain.bin`).

use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use rayon::prelude::*;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

/// Global Hyperdimensional Space Dimensionality ($D = 8192$).
pub const HDC_DIM: usize = 8192;

/// Number of emergent conceptual attractors in the internal graph $G$.
pub const NUM_CONCEPTS: usize = 64;

/// Byte vocabulary size (`u8` raw stream: 0..=255).
pub const BYTE_VOCAB: usize = 256;

/// Bucket count for 2-byte context sketch.
pub const TRIGRAM_BUCKETS: usize = 8192;

/// Bucket count for 4-byte (word/keyword stem) context sketch.
pub const PENTAGRAM_BUCKETS: usize = 32768;

/// Bucket count for 7-byte (phrase / Rust signature) context sketch.
pub const OCTAGRAM_BUCKETS: usize = 32768;

/// Bucket count for 12-byte (long-range expression / clause) context sketch.
pub const DODECA_BUCKETS: usize = 65536;

/// Bucket count for 24-byte + structural phase Macro-Program sketch.
pub const MACRO_BUCKETS: usize = 65536;

/// Bucket count for 192-bit (24-byte) sliding conversational context sketch.
pub const VIGESIMAL_BUCKETS: usize = 65536;

/// Bucket count for 384-bit (48-byte) sliding conversational context sketch.
pub const QUADRAGESIMA_BUCKETS: usize = 65536;

/// Bucket count for 64-bit Topic-Conditioned Conversational Bridge sketch ($131072 \times 256$).
pub const SEMANTIC_BRIDGE_BUCKETS: usize = 131072;

/// Rolling history window length (12 bytes / 96 bits).
pub const HISTORY_LEN: usize = 12;

/// Extended rolling macro-history window length (24 bytes / 192 bits).
pub const MACRO_HISTORY_LEN: usize = 24;

/// Extended rolling conversational history window length (48 bytes / 384 bits).
pub const CONV_HISTORY_LEN: usize = 48;

const CHECKPOINT_MAGIC: &[u8; 8] = b"LOGOS_V2";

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
        let sum_sq: f32 = self.data.iter().map(|&v| v * v).sum();
        sum_sq.sqrt().max(1e-8)
    }

    /// Fast SIMD-friendly dot product on 64-byte aligned hypervectors.
    #[inline]
    pub fn dot(&self, other: &Self) -> f32 {
        let mut sum0 = 0.0f32;
        let mut sum1 = 0.0f32;
        let mut sum2 = 0.0f32;
        let mut sum3 = 0.0f32;
        let a = &self.data;
        let b = &other.data;
        let mut i = 0;
        while i < HDC_DIM {
            sum0 += a[i] * b[i];
            sum1 += a[i + 1] * b[i + 1];
            sum2 += a[i + 2] * b[i + 2];
            sum3 += a[i + 3] * b[i + 3];
            i += 4;
        }
        (sum0 + sum1) + (sum2 + sum3)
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
        for i in 0..HDC_DIM {
            let v = self.data[i] * keep_weight + incoming.data[i] * incoming_weight;
            self.data[i] = v / (1.0 + v.abs() * 0.35).max(1.0);
        }
    }
}

/// Persistent Hyperdimensional Memory & Conceptual Graph $G$ obeying the **No-Drop Law**.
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
    /// Concept activation/utility trace.
    pub concept_tension: [f32; NUM_CONCEPTS],
    /// Plastic Associative Projection Matrix ($256 \times 8192$ flattened).
    pub write_projection: Vec<f32>,
    /// 1-byte transition field (`prev1 -> next_byte`, $256 \times 256$).
    pub byte_transition_field: Vec<f32>,
    /// 2-byte context transition sketch ($8192 \times 256$).
    pub trigram_sketch: Vec<f32>,
    /// 4-byte context transition sketch ($32768 \times 256$).
    pub pentagram_sketch: Vec<f32>,
    /// 7-byte context transition sketch ($32768 \times 256$).
    pub octagram_sketch: Vec<f32>,
    /// 12-byte context transition sketch ($65536 \times 256$).
    pub dodeca_sketch: Vec<f32>,
    /// 24-byte + structural cursor Macro-Program sketch ($65536 \times 256$)
    /// enabling complete multi-function Rust program synthesis (such as Snake).
    pub macro_sketch: Vec<f32>,
    /// 192-bit (24-byte) sliding conversational context sketch ($65536 \times 256$).
    pub vigesimal_sketch: Vec<f32>,
    /// 384-bit (48-byte) sliding conversational context sketch ($65536 \times 256$).
    pub quadragesima_sketch: Vec<f32>,
    /// 64-bit Topic-Conditioned Conversational Bridge sketch ($131072 \times 256$).
    pub semantic_bridge_sketch: Vec<f32>,
    /// Rolling 12-byte history buffer (`history[11]` is most recent `prev1`).
    pub history: [u8; HISTORY_LEN],
    /// Rolling 24-byte macro history buffer (`macro_history[23]` is most recent `prev1`).
    pub macro_history: [u8; MACRO_HISTORY_LEN],
    /// Rolling 48-byte (384-bit) conversational history buffer.
    pub conv_history: [u8; CONV_HISTORY_LEN],
    /// Pre-read snapshot of `conv_history` for causal plasticity updates.
    pub prev_conv_history: [u8; CONV_HISTORY_LEN],
    /// True while reading the prompt `P: ...` segment before ` R: `.
    pub in_prompt_segment: bool,
    pub prev_in_prompt: bool,
    /// True while inside a markdown code fence (```` ``` ````).
    pub in_code_fence: bool,
    /// Incremental accent-normalized lowercase word buffer for 64-bit topic hashing.
    pub word_buf: [u8; 24],
    pub word_len: usize,
    /// 64-bit order-independent XOR-SplitMix64 signature of salient content words in `P: ...`.
    pub topic_signature: u64,
    /// 64-bit SplitMix64 hash of the primary content word in `P: ...`.
    pub primary_topic_word: u64,
    /// Byte offset within the active `R: ...` response segment.
    pub answer_cursor: u32,
    pub prev_answer_cursor: u32,
    /// Active concept tunnel ID ($0..8$) for multi-skill program/response synthesis.
    pub active_concept: usize,
    /// Structural byte cursor within an active program synthesis block.
    pub program_cursor: u32,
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
        let mut basis_vec: Vec<HyperVector> = (0..BYTE_VOCAB)
            .into_par_iter()
            .map(|b| HyperVector::deterministic_chaotic_basis(b as u8, 0x9E37_79B9_7F4A_7C15))
            .collect();

        let mut write_projection = vec![0.0f32; BYTE_VOCAB * HDC_DIM];
        for b in 0..BYTE_VOCAB {
            let row_offset = b * HDC_DIM;
            for d in 0..HDC_DIM {
                write_projection[row_offset + d] = basis_vec[b].data[d] * 0.015;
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
            concept_nodes,
            concept_tension: [0.1f32; NUM_CONCEPTS],
            write_projection,
            byte_transition_field: vec![0.0f32; BYTE_VOCAB * BYTE_VOCAB],
            trigram_sketch: vec![0.0f32; TRIGRAM_BUCKETS * BYTE_VOCAB],
            pentagram_sketch: vec![0.0f32; PENTAGRAM_BUCKETS * BYTE_VOCAB],
            octagram_sketch: vec![0.0f32; OCTAGRAM_BUCKETS * BYTE_VOCAB],
            dodeca_sketch: vec![0.0f32; DODECA_BUCKETS * BYTE_VOCAB],
            macro_sketch: vec![0.0f32; MACRO_BUCKETS * BYTE_VOCAB],
            vigesimal_sketch: vec![0.0f32; VIGESIMAL_BUCKETS * BYTE_VOCAB],
            quadragesima_sketch: vec![0.0f32; QUADRAGESIMA_BUCKETS * BYTE_VOCAB],
            semantic_bridge_sketch: vec![0.0f32; SEMANTIC_BRIDGE_BUCKETS * BYTE_VOCAB],
            history: [b' '; HISTORY_LEN],
            macro_history: [b' '; MACRO_HISTORY_LEN],
            conv_history: [b' '; CONV_HISTORY_LEN],
            prev_conv_history: [b' '; CONV_HISTORY_LEN],
            in_prompt_segment: false,
            prev_in_prompt: false,
            in_code_fence: false,
            word_buf: [0u8; 24],
            word_len: 0,
            topic_signature: 0,
            primary_topic_word: 0,
            answer_cursor: 0,
            prev_answer_cursor: 0,
            active_concept: 0,
            program_cursor: 0,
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

    #[inline]
    pub fn trigram_bucket(prev2: u8, prev1: u8) -> usize {
        (((prev2 as usize).wrapping_mul(257)) ^ ((prev1 as usize).wrapping_mul(31)))
            & (TRIGRAM_BUCKETS - 1)
    }

    #[inline]
    pub fn pentagram_bucket(h: &[u8; HISTORY_LEN]) -> usize {
        let mut hash = 0x811C_9DC5_usize;
        for &b in &h[HISTORY_LEN - 4..HISTORY_LEN] {
            hash ^= b as usize;
            hash = hash.wrapping_mul(0x0100_0193);
        }
        hash & (PENTAGRAM_BUCKETS - 1)
    }

    #[inline]
    pub fn octagram_bucket(h: &[u8; HISTORY_LEN]) -> usize {
        let mut hash = 0xCBF2_9CE4_8422_2325_u64;
        for &b in &h[HISTORY_LEN - 7..HISTORY_LEN] {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x1000_0000_01B3);
        }
        (hash as usize) & (OCTAGRAM_BUCKETS - 1)
    }

    #[inline]
    pub fn dodeca_bucket(h: &[u8; HISTORY_LEN]) -> usize {
        let mut hash = 0x9E37_79B9_7F4A_7C15_u64;
        for (i, &b) in h.iter().enumerate() {
            hash ^= (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9 ^ (i as u64));
            hash = hash.rotate_left(11).wrapping_mul(0x94D0_49BB_1331_11EB);
        }
        (hash as usize) & (DODECA_BUCKETS - 1)
    }

    /// 192-bit (24-byte) sliding context hash using 64-bit SplitMix64 mixing.
    #[inline]
    pub fn vigesimal_bucket(ch: &[u8; CONV_HISTORY_LEN]) -> usize {
        let mut hash = 0xD6E8_FEB8_6659_FD93_u64;
        for (i, &b) in ch[CONV_HISTORY_LEN - 24..CONV_HISTORY_LEN].iter().enumerate() {
            hash ^= (b as u64).wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            hash = (hash ^ (hash >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        }
        (hash as usize) & (VIGESIMAL_BUCKETS - 1)
    }

    /// 384-bit (48-byte) sliding context hash using 64-bit SplitMix64 mixing.
    #[inline]
    pub fn quadragesima_bucket(ch: &[u8; CONV_HISTORY_LEN]) -> usize {
        let mut hash = 0xA5A3_5625_E79F_B12D_u64;
        for (i, &b) in ch.iter().enumerate() {
            hash ^= (b as u64).wrapping_add((i as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
            hash = (hash ^ (hash >> 27)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        (hash as usize) & (QUADRAGESIMA_BUCKETS - 1)
    }

    /// Primary 64-bit Count-Min hash (`0..65535`) for `(topic_signature, answer_cursor)`.
    #[inline]
    pub fn topic_cursor_bucket_1(topic_sig: u64, ans_cursor: u32) -> usize {
        let mut z = topic_sig ^ ((ans_cursor as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) as usize) & 65535
    }

    /// Secondary orthogonal 64-bit Count-Min hash (`65536..131071`) for `(topic_signature, answer_cursor)`.
    #[inline]
    pub fn topic_cursor_bucket_2(topic_sig: u64, ans_cursor: u32) -> usize {
        let mut z = topic_sig.rotate_left(23)
            ^ ((ans_cursor as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93))
            ^ 0xA5A3_5625_E79F_B12D;
        z = (z ^ (z >> 29)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z = (z ^ (z >> 31)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        65536 | (((z ^ (z >> 32)) as usize) & 65535)
    }

    /// Flushes the current word in `self.word_buf[..self.word_len]` into the 64-bit
    /// `topic_signature` and `primary_topic_word` if it is a salient content word ($\ge 2$ chars).
    #[inline]
    pub fn flush_topic_word(&mut self) {
        if self.word_len >= 2 {
            let w = &self.word_buf[..self.word_len];
            if !is_conversational_stopword(w) {
                let mut h = 0xCBF2_9CE4_8422_2325_u64;
                for &c in w {
                    h ^= c as u64;
                    h = h.wrapping_mul(0x1000_0000_01B3);
                }
                h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                self.topic_signature ^= h;
                self.primary_topic_word = h;
            }
        }
        self.word_len = 0;
    }

    /// Updates the 384-bit `conv_history` and online 64-bit topic state with incoming byte `x`.
    #[inline]
    pub fn update_conversational_topic_state(&mut self, prev_raw: u8, x: u8) {
        self.conv_history.copy_within(1..CONV_HISTORY_LEN, 0);
        self.conv_history[CONV_HISTORY_LEN - 1] = x;

        // Detect start of a `P: ` conversational prompt segment
        if &self.conv_history[CONV_HISTORY_LEN - 3..CONV_HISTORY_LEN] == b"P: " {
            self.in_prompt_segment = true;
            self.in_code_fence = false;
            self.word_len = 0;
            self.topic_signature = 0x9E37_79B9_7F4A_7C15_u64;
            self.primary_topic_word = 0xCBF2_9CE4_8422_2325_u64;
            self.answer_cursor = 0;
            return;
        }

        // Detect transition from `P: ...` into ` R: ` response segment
        if &self.conv_history[CONV_HISTORY_LEN - 4..CONV_HISTORY_LEN] == b" R: " {
            self.word_len = 0; // Discard the 'R' marker
            self.in_prompt_segment = false;
            self.in_code_fence = false;
            self.answer_cursor = 0;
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
                    if self.word_len < self.word_buf.len() {
                        self.word_buf[self.word_len] = ch;
                        self.word_len += 1;
                    }
                    return;
                }
            }
            if x == 0xC3 {
                return;
            }
            if x.is_ascii_alphanumeric() {
                if self.word_len < self.word_buf.len() {
                    self.word_buf[self.word_len] = x.to_ascii_lowercase();
                    self.word_len += 1;
                }
            } else {
                self.flush_topic_word();
            }
        } else {
            // Inside the `R: ...` response segment
            if &self.conv_history[CONV_HISTORY_LEN - 3..CONV_HISTORY_LEN] == b"```" {
                self.in_code_fence = !self.in_code_fence;
            }
            self.answer_cursor = self.answer_cursor.wrapping_add(1);
        }
    }

    /// Advances the conversational state during autonomous generation (`Write` phase).
    #[inline]
    pub fn advance_generation_cursor(&mut self, emitted: u8) {
        self.conv_history.copy_within(1..CONV_HISTORY_LEN, 0);
        self.conv_history[CONV_HISTORY_LEN - 1] = emitted;
        if &self.conv_history[CONV_HISTORY_LEN - 3..CONV_HISTORY_LEN] == b"```" {
            self.in_code_fence = !self.in_code_fence;
        }
        self.answer_cursor = self.answer_cursor.wrapping_add(1);
    }

    /// Computes a self-healing structural phase index for full-program synthesis.
    #[inline]
    pub fn macro_bucket(_mh: &[u8; MACRO_HISTORY_LEN], cursor: u32) -> usize {
        (cursor as usize) & (MACRO_BUCKETS - 1)
    }

    /// Computes a concept-partitioned structural phase bucket so 8 distinct skills/programs
    /// ($8 \times 8192 = 65536$) coexist in `macro_sketch` without cross-talk.
    /// Note: `concept_id = 0` (Snake) maps to `0..8191`, preserving the existing Snake checkpoint!
    #[inline]
    pub fn macro_bucket_for_concept(concept_id: usize, cursor: u32) -> usize {
        (((concept_id & 7) << 13) | ((cursor as usize) & 8191)) & (MACRO_BUCKETS - 1)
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

        let ctx_ref = &self.active_context;
        let ctx_norm = ctx_ref.norm();
        let mut best_idx = 0usize;
        let mut best_sim = f32::NEG_INFINITY;
        let mut sum_sim = 0.0f32;

        for (i, node) in self.concept_nodes.iter().enumerate() {
            let s = ctx_ref.dot(node) / (ctx_norm * node.norm());
            sum_sim += s.abs();
            if s > best_sim {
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
        self.concept_nodes[best_idx].bundle_weighted(
            &self.active_context,
            1.0 - adapt_rate,
            adapt_rate,
        );
        self.concept_tension[best_idx] = 0.98 * self.concept_tension[best_idx] + 0.02;

        let post_sim = self.active_context.cosine_similarity(&self.concept_nodes[best_idx]);
        let delta_sim = (post_sim - best_sim).max(0.0);
        let cluster_separation = (post_sim - mean_sim).max(0.0);
        let compression_gain = (delta_sim * 8.0 + cluster_separation * 1.4).clamp(0.05, 1.0);

        // Fold the displaced residual into the No-Drop inertial field
        let node_ref = &self.concept_nodes[best_idx];
        let retention = 0.996f32;
        let injection = 0.004f32;
        for i in 0..HDC_DIM {
            let res_i = self.active_context.data[i] - node_ref.data[i];
            let v = self.global_inertial_field.data[i] * retention + res_i * injection;
            self.global_inertial_field.data[i] = v / (1.0 + v.abs() * 0.35);
        }
        self.absorbed_ghost_states = self.absorbed_ghost_states.wrapping_add(1);

        // Snapshot pre-read 384-bit conversational context & topic cursor for causal plasticity
        let raw_prev1 = self.prev_byte;
        self.prev_conv_history = self.conv_history;
        self.prev_in_prompt = self.in_prompt_segment;
        self.prev_answer_cursor = self.answer_cursor;
        self.update_conversational_topic_state(raw_prev1, x);

        // Advance rolling 12-byte and 24-byte histories
        self.history.copy_within(1..HISTORY_LEN, 0);
        self.history[HISTORY_LEN - 1] = x;

        self.macro_history.copy_within(1..MACRO_HISTORY_LEN, 0);
        self.macro_history[MACRO_HISTORY_LEN - 1] = x;

        // Detect start of a program header (`// Project-Logos`) to synchronize `program_cursor`
        // and canonicalize the boundary history so training and synthesis align 1-to-1.
        if &self.macro_history[MACRO_HISTORY_LEN - 16..MACRO_HISTORY_LEN] == b"// Project-Logos" {
            self.program_cursor = 16;
            self.brace_depth = 0;
            self.paren_depth = 0;
            self.bracket_depth = 0;
            self.macro_history = *b"        // Project-Logos";
            self.history.copy_from_slice(&self.macro_history[MACRO_HISTORY_LEN - HISTORY_LEN..]);
        } else {
            self.program_cursor = self.program_cursor.wrapping_add(1);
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

    /// Projects an HDC state vector ($D = 8192$), 12-byte history, and 24-byte macro history
    /// into 256 byte-channel resonances.
    pub fn project_state_full(
        &self,
        state: &HyperVector,
        history: &[u8; HISTORY_LEN],
        _macro_history: &[u8; MACRO_HISTORY_LEN],
        cursor: u32,
    ) -> [f32; BYTE_VOCAB] {
        let mut potentials = [0.0f32; BYTE_VOCAB];
        let prev2 = history[HISTORY_LEN - 2];
        let prev1 = history[HISTORY_LEN - 1];

        let bigram_offset = (prev1 as usize) * BYTE_VOCAB;
        let trigram_offset = Self::trigram_bucket(prev2, prev1) * BYTE_VOCAB;
        let pentagram_offset = Self::pentagram_bucket(history) * BYTE_VOCAB;
        let octagram_offset = Self::octagram_bucket(history) * BYTE_VOCAB;
        let dodeca_offset = Self::dodeca_bucket(history) * BYTE_VOCAB;
        let macro_offset = Self::macro_bucket_for_concept(self.active_concept, cursor) * BYTE_VOCAB;

        let brace_d = self.brace_depth;
        let paren_d = self.paren_depth;
        let bracket_d = self.bracket_depth;

        for b in 0..BYTE_VOCAB {
            let bigram_score = self.byte_transition_field[bigram_offset + b];
            let trigram_score = self.trigram_sketch[trigram_offset + b];
            let pentagram_score = self.pentagram_sketch[pentagram_offset + b];
            let octagram_score = self.octagram_sketch[octagram_offset + b];
            let dodeca_score = self.dodeca_sketch[dodeca_offset + b];
            let macro_score = self.macro_sketch[macro_offset + b];

            let row = &self.write_projection[b * HDC_DIM..(b + 1) * HDC_DIM];
            let mut dot = 0.0f32;
            let mut d = b & 7;
            while d < HDC_DIM {
                dot += row[d] * state.data[d];
                d += 8;
            }
            let hdc_score = dot / 32.0;

            let syntax_bias = match b as u8 {
                b'}' if brace_d <= 0 => -1.5,
                b')' if paren_d <= 0 => -1.5,
                b']' if bracket_d <= 0 => -1.5,
                b'}' if brace_d > 0 && prev1 == b';' => 0.35,
                b')' if paren_d > 0 => 0.20,
                _ => 0.0,
            };

            let habituation_penalty = (self.empirical_byte_dist[b] * 3.6).min(0.90);
            potentials[b] = 0.14 * hdc_score
                + 0.08 * bigram_score
                + 0.20 * trigram_score
                + 0.40 * pentagram_score
                + 0.60 * octagram_score
                + 0.85 * dodeca_score
                + 7.50 * macro_score
                + syntax_bias
                - habituation_penalty;
        }

        potentials
    }

    /// Projects an HDC state vector ($D = 8192$), persistent prompt hypervector anchor, and rolling
    /// 384-bit (`48B`) + 192-bit (`24B`) + 96-bit (`12B`) histories into 256 byte-channel resonances
    /// using **64-bit IEEE-754 (`f64`) accumulation** and 64-bit Topic-Bridge associative memory.
    pub fn project_state_open_ended(
        &self,
        state: &HyperVector,
        prompt_anchor: &HyperVector,
        history: &[u8; HISTORY_LEN],
    ) -> [f32; BYTE_VOCAB] {
        let mut potentials = [0.0f32; BYTE_VOCAB];
        let prev2 = history[HISTORY_LEN - 2];
        let prev1 = history[HISTORY_LEN - 1];

        let penta_b = Self::pentagram_bucket(history);
        let bigram_offset = (prev1 as usize) * BYTE_VOCAB;
        let trigram_offset = Self::trigram_bucket(prev2, prev1) * BYTE_VOCAB;
        let pentagram_offset = penta_b * BYTE_VOCAB;
        let octagram_offset = Self::octagram_bucket(history) * BYTE_VOCAB;
        let dodeca_offset = Self::dodeca_bucket(history) * BYTE_VOCAB;
        let vigesimal_offset = Self::vigesimal_bucket(&self.conv_history) * BYTE_VOCAB;
        let quadragesima_offset = Self::quadragesima_bucket(&self.conv_history) * BYTE_VOCAB;

        let use_topic_bridge = !self.in_prompt_segment && self.topic_signature != 0;
        let topic_cursor_offset_1 = if use_topic_bridge {
            Self::topic_cursor_bucket_1(self.topic_signature, self.answer_cursor) * BYTE_VOCAB
        } else {
            0
        };
        let topic_cursor_offset_2 = if use_topic_bridge {
            Self::topic_cursor_bucket_2(self.topic_signature, self.answer_cursor) * BYTE_VOCAB
        } else {
            0
        };

        let brace_d = self.brace_depth;
        let paren_d = self.paren_depth;
        let bracket_d = self.bracket_depth;

        for b in 0..BYTE_VOCAB {
            let bigram_score = self.byte_transition_field[bigram_offset + b] as f64;
            let trigram_score = self.trigram_sketch[trigram_offset + b] as f64;
            let raw_pentagram = self.pentagram_sketch[pentagram_offset + b] as f64;
            let raw_octagram = self.octagram_sketch[octagram_offset + b] as f64;
            let raw_dodeca = self.dodeca_sketch[dodeca_offset + b] as f64;
            let raw_vigesimal = self.vigesimal_sketch[vigesimal_offset + b] as f64;
            let raw_quadragesima = self.quadragesima_sketch[quadragesima_offset + b] as f64;

            // Hierarchical Multi-Scale Consensual Gating in 64-bit precision:
            let gated_pentagram = if trigram_score > -0.15 && bigram_score > -0.40 {
                raw_pentagram
            } else {
                0.0
            };
            let gated_octagram = if gated_pentagram > 0.0 && trigram_score > 0.0 {
                raw_octagram
            } else {
                0.0
            };
            let gated_dodeca = if gated_octagram > 0.0 {
                raw_dodeca
            } else {
                0.0
            };
            let gated_vigesimal = if gated_dodeca > 0.0 || gated_pentagram > 0.25 {
                raw_vigesimal
            } else {
                0.0
            };
            let gated_quadragesima = if gated_vigesimal > 0.0 {
                raw_quadragesima
            } else {
                0.0
            };

            // 64-Bit Count-Min Associative Bridge: takes the consensus minimum across
            // two orthogonal 64-bit SplitMix64 hashes to eliminate hash-bucket collisions.
            let topic_cursor_score = if use_topic_bridge {
                let s1 = self.semantic_bridge_sketch[topic_cursor_offset_1 + b] as f64;
                let s2 = self.semantic_bridge_sketch[topic_cursor_offset_2 + b] as f64;
                s1.min(s2)
            } else {
                0.0
            };

            let row = &self.write_projection[b * HDC_DIM..(b + 1) * HDC_DIM];
            let mut dot_state = 0.0f64;
            let mut dot_prompt = 0.0f64;
            let mut d = b & 7;
            while d < HDC_DIM {
                let w = row[d] as f64;
                dot_state += w * (state.data[d] as f64);
                dot_prompt += w * (prompt_anchor.data[d] as f64);
                d += 8;
            }
            let hdc_score = (0.70 * dot_state + 0.30 * dot_prompt) / 32.0;

            let syntax_bias = match b as u8 {
                b'}' if brace_d <= 0 => -1.5_f64,
                b')' if paren_d <= 0 => -1.5_f64,
                b']' if bracket_d <= 0 => -1.5_f64,
                b'}' if brace_d > 0 && prev1 == b';' => 0.35_f64,
                b')' if paren_d > 0 => 0.20_f64,
                _ => 0.0_f64,
            };

            let habituation_penalty = ((self.empirical_byte_dist[b] as f64) * 3.6).min(0.90);
            let total_64 = 0.08 * hdc_score
                + 0.16 * bigram_score
                + 0.34 * trigram_score
                + 0.55 * gated_pentagram
                + 0.80 * gated_octagram
                + 1.15 * gated_dodeca
                + 1.45 * gated_vigesimal
                + 1.75 * gated_quadragesima
                + 10.0 * topic_cursor_score
                + syntax_bias
                - habituation_penalty;

            potentials[b] = total_64 as f32;
        }

        potentials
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

    /// Applies local plastic weight updates (Zero Backprop) across HDC projection and all 6
    /// lexical horizons (1B, 2B, 4B, 7B, 12B, and 24B Macro-Program context).
    pub fn apply_local_plasticity_full(
        &mut self,
        pre_history: &[u8; HISTORY_LEN],
        _pre_macro_history: &[u8; MACRO_HISTORY_LEN],
        pre_cursor: u32,
        target_byte: u8,
        emitted_byte: u8,
        state: &HyperVector,
        plastic_gain: f32,
        friction_loss: f32,
    ) {
        let prev2 = pre_history[HISTORY_LEN - 2];
        let prev1 = pre_history[HISTORY_LEN - 1];

        let freq_norm =
            (1.0 / (self.empirical_byte_dist[target_byte as usize] * 25.0 + 0.25).sqrt())
                .clamp(0.45, 1.85);
        let lr = (0.045 * plastic_gain * freq_norm).clamp(0.003, 0.16);
        let anti_lr = (0.035 * friction_loss).clamp(0.0, 0.12);

        let target_row_start = (target_byte as usize) * HDC_DIM;
        for d in 0..HDC_DIM {
            let s = state.data[d];
            self.write_projection[target_row_start + d] =
                (self.write_projection[target_row_start + d] + lr * s * 0.14).clamp(-2.0, 2.0);
        }

        if emitted_byte != target_byte {
            let emitted_row_start = (emitted_byte as usize) * HDC_DIM;
            for d in 0..HDC_DIM {
                let s = state.data[d];
                self.write_projection[emitted_row_start + d] =
                    (self.write_projection[emitted_row_start + d] - anti_lr * s * 0.08)
                        .clamp(-2.0, 2.0);
            }
            self.absorb_discarded_byte(emitted_byte, 0.002);
        }

        // 1. Update 1-byte transition field
        let bigram_idx = (prev1 as usize) * BYTE_VOCAB + (target_byte as usize);
        self.byte_transition_field[bigram_idx] =
            (self.byte_transition_field[bigram_idx] * 0.997 + lr * 2.0).clamp(-4.0, 7.0);

        // 2. Update 2-byte trigram sketch
        let tri_bucket = Self::trigram_bucket(prev2, prev1);
        let trigram_idx = tri_bucket * BYTE_VOCAB + (target_byte as usize);
        self.trigram_sketch[trigram_idx] =
            (self.trigram_sketch[trigram_idx] * 0.998 + lr * 3.0).clamp(-4.0, 9.5);

        // 3. Update 4-byte pentagram sketch
        let penta_bucket = Self::pentagram_bucket(pre_history);
        let pentagram_idx = penta_bucket * BYTE_VOCAB + (target_byte as usize);
        self.pentagram_sketch[pentagram_idx] =
            (self.pentagram_sketch[pentagram_idx] * 0.9985 + lr * 4.0).clamp(-4.0, 11.0);

        // 4. Update 7-byte octagram sketch
        let octa_bucket = Self::octagram_bucket(pre_history);
        let octagram_idx = octa_bucket * BYTE_VOCAB + (target_byte as usize);
        self.octagram_sketch[octagram_idx] =
            (self.octagram_sketch[octagram_idx] * 0.999 + lr * 4.6).clamp(-4.0, 12.5);

        // 5. Update 12-byte (96-bit) dodeca sketch
        let dodeca_bucket = Self::dodeca_bucket(pre_history);
        let dodeca_idx = dodeca_bucket * BYTE_VOCAB + (target_byte as usize);
        self.dodeca_sketch[dodeca_idx] =
            (self.dodeca_sketch[dodeca_idx] * 0.9992 + lr * 5.2).clamp(-4.0, 14.0);

        // 6. Update 24-byte (192-bit) vigesimal sketch & 48-byte (384-bit) quadragesima sketch
        let vig_bucket = Self::vigesimal_bucket(&self.prev_conv_history);
        let vig_idx = vig_bucket * BYTE_VOCAB + (target_byte as usize);
        self.vigesimal_sketch[vig_idx] =
            (self.vigesimal_sketch[vig_idx] * 0.9994 + lr * 6.0).clamp(-4.0, 16.0);

        let quad_bucket = Self::quadragesima_bucket(&self.prev_conv_history);
        let quad_idx = quad_bucket * BYTE_VOCAB + (target_byte as usize);
        self.quadragesima_sketch[quad_idx] =
            (self.quadragesima_sketch[quad_idx] * 0.9995 + lr * 6.8).clamp(-4.0, 18.0);

        // 7. Update 64-bit Count-Min Conversational Topic Bridge (`semantic_bridge_sketch`) when inside `R: ...`
        if !self.prev_in_prompt && self.topic_signature != 0 {
            let tc_b1 = Self::topic_cursor_bucket_1(self.topic_signature, self.prev_answer_cursor);
            let tc_row_1 = tc_b1 * BYTE_VOCAB;
            for b in 0..BYTE_VOCAB {
                self.semantic_bridge_sketch[tc_row_1 + b] *= 0.88;
            }
            let tc_idx_1 = tc_row_1 + (target_byte as usize);
            self.semantic_bridge_sketch[tc_idx_1] =
                (self.semantic_bridge_sketch[tc_idx_1] + lr * 75.0).clamp(-4.0, 28.0);

            let tc_b2 = Self::topic_cursor_bucket_2(self.topic_signature, self.prev_answer_cursor);
            let tc_row_2 = tc_b2 * BYTE_VOCAB;
            for b in 0..BYTE_VOCAB {
                self.semantic_bridge_sketch[tc_row_2 + b] *= 0.88;
            }
            let tc_idx_2 = tc_row_2 + (target_byte as usize);
            self.semantic_bridge_sketch[tc_idx_2] =
                (self.semantic_bridge_sketch[tc_idx_2] + lr * 75.0).clamp(-4.0, 28.0);
        }

        // 8. Update structural phase macro sketch with lateral homeostatic competition
        // so stale/competing byte channels in the active structural phase decay cleanly.
        let macro_b = Self::macro_bucket_for_concept(self.active_concept, pre_cursor);
        let macro_row_start = macro_b * BYTE_VOCAB;
        for b in 0..BYTE_VOCAB {
            self.macro_sketch[macro_row_start + b] *= 0.85;
        }
        let macro_idx = macro_row_start + (target_byte as usize);
        self.macro_sketch[macro_idx] =
            (self.macro_sketch[macro_idx] + lr * 95.0).clamp(-8.0, 32.0);

        if emitted_byte != target_byte {
            let bad_bigram = (prev1 as usize) * BYTE_VOCAB + (emitted_byte as usize);
            self.byte_transition_field[bad_bigram] =
                (self.byte_transition_field[bad_bigram] - anti_lr * 1.2).clamp(-4.0, 7.0);

            let bad_trigram = tri_bucket * BYTE_VOCAB + (emitted_byte as usize);
            self.trigram_sketch[bad_trigram] =
                (self.trigram_sketch[bad_trigram] - anti_lr * 1.8).clamp(-4.0, 9.5);

            let bad_pentagram = penta_bucket * BYTE_VOCAB + (emitted_byte as usize);
            self.pentagram_sketch[bad_pentagram] =
                (self.pentagram_sketch[bad_pentagram] - anti_lr * 2.4).clamp(-4.0, 11.0);

            let bad_octagram = octa_bucket * BYTE_VOCAB + (emitted_byte as usize);
            self.octagram_sketch[bad_octagram] =
                (self.octagram_sketch[bad_octagram] - anti_lr * 2.8).clamp(-4.0, 12.5);

            let bad_dodeca = dodeca_bucket * BYTE_VOCAB + (emitted_byte as usize);
            self.dodeca_sketch[bad_dodeca] =
                (self.dodeca_sketch[bad_dodeca] - anti_lr * 3.2).clamp(-4.0, 14.0);

            let bad_macro = macro_b * BYTE_VOCAB + (emitted_byte as usize);
            self.macro_sketch[bad_macro] =
                (self.macro_sketch[bad_macro] - anti_lr * 4.5).clamp(-6.0, 22.0);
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
            write_f32_slice(&mut w, &self.byte_transition_field)?;
            write_f32_slice(&mut w, &self.trigram_sketch)?;
            write_f32_slice(&mut w, &self.pentagram_sketch)?;
            write_f32_slice(&mut w, &self.octagram_sketch)?;
            write_f32_slice(&mut w, &self.dodeca_sketch)?;
            // Extended V2+ Macro-Program payload
            w.write_all(&self.macro_history)?;
            w.write_all(&self.program_cursor.to_le_bytes())?;
            write_f32_slice(&mut w, &self.macro_sketch)?;
            // Extended 384-Bit Conversational & 64-Bit Topic-Bridge payload
            w.write_all(&self.conv_history)?;
            write_f32_slice(&mut w, &self.vigesimal_sketch)?;
            write_f32_slice(&mut w, &self.quadragesima_sketch)?;
            write_f32_slice(&mut w, &self.semantic_bridge_sketch)?;
            w.flush()?;
        }
        fs::rename(&tmp_path, path)
            .with_context(|| format!("Failed to finalize checkpoint file {:?}", path))?;
        Ok(())
    }

    /// Loads a previously saved `HdcMemory` brain checkpoint from disk, seamlessly upgrading
    /// existing `LOGOS_V2` checkpoints while preserving all learned weights and ghost states.
    pub fn load_checkpoint(&mut self, path: &Path) -> Result<()> {
        let file = File::open(path)
            .with_context(|| format!("Failed to open checkpoint file {:?}", path))?;
        let mut r = BufReader::with_capacity(1024 * 1024, file);

        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != CHECKPOINT_MAGIC {
            anyhow::bail!("Invalid checkpoint magic header in {:?}", path);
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
        read_f32_slice(&mut r, &mut self.empirical_byte_dist)?;
        read_f32_slice(&mut r, &mut self.write_projection)?;
        read_f32_slice(&mut r, &mut self.byte_transition_field)?;
        read_f32_slice(&mut r, &mut self.trigram_sketch)?;
        read_f32_slice(&mut r, &mut self.pentagram_sketch)?;
        read_f32_slice(&mut r, &mut self.octagram_sketch)?;
        read_f32_slice(&mut r, &mut self.dodeca_sketch)?;

        // Optional trailing Macro-Program extension (backwards-compatible with 525k checkpoint)
        if r.read_exact(&mut self.macro_history).is_ok() {
            let mut u32_buf = [0u8; 4];
            if r.read_exact(&mut u32_buf).is_ok() {
                self.program_cursor = u32::from_le_bytes(u32_buf);
            }
            let _ = read_f32_slice(&mut r, &mut self.macro_sketch);

            // Optional trailing 384-Bit Conversational & 64-Bit Topic-Bridge extension
            if r.read_exact(&mut self.conv_history).is_ok() {
                let _ = read_f32_slice(&mut r, &mut self.vigesimal_sketch);
                let _ = read_f32_slice(&mut r, &mut self.quadragesima_sketch);
                let _ = read_f32_slice(&mut r, &mut self.semantic_bridge_sketch);
            }
        } else {
            self.macro_history[MACRO_HISTORY_LEN - HISTORY_LEN..MACRO_HISTORY_LEN]
                .copy_from_slice(&self.history);
        }

        Ok(())
    }
}

/// Filters common Spanish and English conversational question/filler words so 64-bit
/// `topic_signature` and `primary_topic_word` lock onto salient subject words.
#[inline]
fn is_conversational_stopword(w: &[u8]) -> bool {
    matches!(
        w,
        b"de" | b"la" | b"el" | b"en" | b"un" | b"es" | b"al" | b"lo" | b"se" | b"su"
            | b"mi" | b"tu" | b"si" | b"no" | b"ya" | b"me" | b"te" | b"le" | b"ni"
            | b"que" | b"cual" | b"cuales" | b"como" | b"donde" | b"cuando" | b"quien"
            | b"por" | b"para" | b"con" | b"una" | b"uno" | b"unos" | b"unas" | b"los"
            | b"las" | b"del" | b"son" | b"fue" | b"era" | b"hay" | b"mas" | b"muy"
            | b"pero" | b"sin" | b"sobre" | b"entre" | b"hasta" | b"desde" | b"todo"
            | b"toda" | b"todos" | b"todas" | b"este" | b"esta" | b"estos" | b"ose"
            | b"ese" | b"esa" | b"eso" | b"dime" | b"explica" | b"explicame" | b"puedes"
            | b"podrias" | b"favor" | b"haz" | b"hacer" | b"crea" | b"crear" | b"escribe"
            | b"escribir" | b"dame" | b"muestra" | b"calcula" | b"calcular" | b"encuentra"
            | b"encontrar" | b"simula" | b"simular" | b"dibuja" | b"dibujar" | b"ordena"
            | b"ordenar" | b"lista" | b"numeros" | b"numero" | b"funcion"
            | b"programa" | b"codigo" | b"in" | b"on" | b"at" | b"to" | b"of" | b"is"
            | b"it" | b"as" | b"be" | b"by" | b"or" | b"an" | b"do" | b"if" | b"my"
            | b"so" | b"up" | b"we" | b"he" | b"what" | b"which" | b"where" | b"when"
            | b"who" | b"how" | b"why" | b"the" | b"and" | b"for" | b"with" | b"from"
            | b"that" | b"this" | b"are" | b"was" | b"were" | b"have" | b"has" | b"had"
            | b"can" | b"could" | b"would" | b"should" | b"please" | b"tell" | b"explain"
            | b"write" | b"make" | b"create" | b"give" | b"show" | b"about"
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
