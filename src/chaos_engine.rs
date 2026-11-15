//! # Module: `chaos_engine`
//! 10-Chain Deterministic Chaotic Swarm Engine ($K = 10$) with Nonlinear Stretching, Folding,
//! and Constructive Interference Collapse.
//!
//! ## Core Principles
//! - **Zero `rand` Dependency:** Driven strictly by deterministic chaotic maps (Coupled Logistic-Tent
//!   + Baker's Stretching/Folding + Kuramoto Phase Interference) seeded by OS nanosecond entropy
//!   and the incoming text byte stream.
//! - **10 Parallel Trajectories ($K = 10$):** Evolved concurrently via `rayon` lock-free parallelism.
//! - **Swarm Collapse:** Writing/emission occurs via wave interference across the 10 chains.
//! - **No-Drop Law Compliance:** Non-dominant chain states are never dropped; they are folded back
//!   into `HdcMemory`'s global inertial field after each collapse.

use crate::hdc_memory::{BYTE_VOCAB, HDC_DIM, HdcMemory, HyperVector};
use crossbeam::atomic::AtomicCell;

use std::time::{SystemTime, UNIX_EPOCH};

/// Number of parallel chaotic chains in the Swarm ($K = 10$).
pub const NUM_CHAINS: usize = 10;

/// Distinct base nonlinear stretching factors $\lambda_k \in (3.58, 3.999)$ in the chaotic regime
/// (beyond the Feigenbaum accumulation point $\lambda_\infty \approx 3.5699456$).
pub const BASE_STRETCH_FACTORS: [f64; NUM_CHAINS] = [
    3.582_491_73,
    3.629_104_82,
    3.678_519_44,
    3.731_882_19,
    3.784_209_61,
    3.839_651_07,
    3.887_314_55,
    3.931_778_23,
    3.968_442_91,
    3.996_815_37,
];

/// State of a single deterministic chaotic trajectory $k \in \{0..9\}$.
#[derive(Clone)]
pub struct ChaoticChain {
    /// Chain identifier $k \in 0..10$.
    pub id: usize,
    /// Base nonlinear stretching parameter $\lambda_k$.
    pub base_lambda: f64,
    /// Effective stretching parameter modulated by dissonance turbulence $\mathcal{L}_{\text{fric}}$.
    pub effective_lambda: f64,
    /// Internal chaotic scalar driver $u_k \in (0, 1)$ (Logistic-Tent-Baker state).
    pub chaotic_driver: f64,
    /// Instantaneous phase angle $\theta_k \in [0, 2\pi)$ for constructive/destructive interference.
    pub phase_angle: f64,
    /// Trajectory hypervector $S_k(t) \in \mathbb{R}^{8192}$ in the HDC space.
    pub state_hv: HyperVector,
    /// Wave amplitude distribution across the 256 byte channels ($\psi_k \in \mathbb{R}^{256}$).
    pub byte_wave: [f32; BYTE_VOCAB],
    /// Candidate byte selected by this chain's local maximum.
    pub candidate_byte: u8,
    /// Local confidence / coherence of this chain's wave peak.
    pub local_coherence: f32,
}

impl ChaoticChain {
    /// Initializes chain $k$ using hardware temporal entropy and deterministic chaotic seeding.
    pub fn new(id: usize, hw_entropy_ns: u128) -> Self {
        let base_lambda = BASE_STRETCH_FACTORS[id];
        // Mix hardware nanosecond entropy with chain index using golden ratio fractional folding
        let seed_mix = ((hw_entropy_ns as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add((id as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9)))
            as f64;
        let mut u = (seed_mix * 1e-12 * std::f64::consts::FRAC_1_PI).fract().abs();
        if u <= 0.001 || u >= 0.999 {
            u = 0.135792468 + (id as f64) * 0.071;
        }

        let state_hv = HyperVector::deterministic_chaotic_basis(
            (id * 25) as u8,
            (hw_entropy_ns as u64) ^ ((id as u64) << 16),
        );

        Self {
            id,
            base_lambda,
            effective_lambda: base_lambda,
            chaotic_driver: u,
            phase_angle: (u * std::f64::consts::TAU).rem_euclid(std::f64::consts::TAU),
            state_hv,
            byte_wave: [0.0f32; BYTE_VOCAB],
            candidate_byte: b' ',
            local_coherence: 0.1,
        }
    }

    /// Advances the chain's deterministic chaotic map by one step fed by byte entropy `input_byte`
    /// and turbulence level `turbulence` ($\mathcal{L}_{\text{fric}}$).
    /// Applies **Stretching** (multiplication by $\lambda_k$) and **Folding** (modular Baker's fold + $\tanh$).
    pub fn stretch_and_fold(
        &mut self,
        input_byte: u8,
        active_context: &HyperVector,
        inertial_field: &HyperVector,
        base_potentials: &[f32; BYTE_VOCAB],
        turbulence: f32,
        mean_phase: f64,
        coupling_strength: f64,
    ) {
        // Modulate stretching parameter within the chaotic band [3.57, 3.9995]
        let turb_shift = (turbulence as f64 * 0.18) * ((self.id as f64 + 1.0) * 0.73).sin().abs();
        self.effective_lambda = (self.base_lambda + turb_shift).clamp(3.571, 3.9995);

        // Byte entropy injection in (0, 1)
        let byte_entropy = ((input_byte as f64) + 0.5) / 256.0;

        // 1. STRETCHING & FOLDING on scalar chaotic driver (Coupled Logistic + Baker's Fold)
        let u = self.chaotic_driver;
        let logistic = self.effective_lambda * u * (1.0 - u);
        let baker_fold = if u < 0.5 {
            2.0 * u
        } else {
            2.0 * (1.0 - u)
        };
        let mut next_u = (0.68 * logistic + 0.22 * baker_fold + 0.10 * byte_entropy).fract();
        if next_u <= 1e-6 || next_u >= 0.999999 {
            next_u = (byte_entropy * 0.61803398875 + (self.id as f64) * 0.083).fract();
        }
        self.chaotic_driver = next_u;

        // 2. Kuramoto phase evolution with turbulence perturbation
        let natural_freq = 0.15 + (self.id as f64) * 0.025 * (1.0 + turbulence as f64);
        let phase_pull = coupling_strength * (mean_phase - self.phase_angle).sin();
        self.phase_angle = (self.phase_angle
            + natural_freq
            + phase_pull
            + (next_u - 0.5) * (turbulence as f64) * 0.8)
            .rem_euclid(std::f64::consts::TAU);

        // 3. Nonlinear Stretching & Folding in the D=8192 Hyperdimensional Space
        // Stride permutation index determined by chain ID and chaotic driver
        let fold_shift = (((next_u * 127.0) as usize) + self.id * 7 + 1) & (HDC_DIM - 1);
        let stretch_gain = (1.05 + 0.35 * turbulence) * (self.effective_lambda as f32 / 3.8);
        let phase_cos = (self.phase_angle.cos() as f32) * 0.15;

        // Same in-place update as a single loop over i with folded index (i + shift) mod D:
        // for i < D - shift the folded neighbour has not been updated yet (read the old value);
        // for i >= D - shift it wraps to an index < shift that was already updated (new value).
        // Splitting it into two contiguous loops lets the compiler vectorize it.
        let shift = fold_shift;
        let split = HDC_DIM - shift;
        let old_state = self.state_hv.data;
        let new_state = &mut self.state_hv.data;
        for i in 0..split {
            let fi = i + shift;
            new_state[i] = chaos_cell(
                stretch_gain,
                phase_cos,
                old_state[i],
                active_context.data[i],
                inertial_field.data[fi],
                old_state[fi],
                active_context.data[fi],
            );
        }
        let (head, tail) = new_state.split_at_mut(split);
        for (j, out) in tail.iter_mut().enumerate() {
            let i = split + j;
            *out = chaos_cell(
                stretch_gain,
                phase_cos,
                old_state[i],
                active_context.data[i],
                inertial_field.data[j],
                head[j],
                active_context.data[j],
            );
        }

        // 4. Compute this chain's 256-channel byte wave interference amplitude
        let mut local_chaotic_u = next_u;
        let mut max_amp = f32::NEG_INFINITY;
        let mut best_b = b' ';
        let mut energy_sum = 0.0f32;

        // Each chain explores chaotic variations around the HDC associative potential
        // proportional to current dissonance turbulence and its individual stretching factor.
        let lambda_ratio = ((self.effective_lambda - 3.57) / 0.43) as f32;
        let exploration_scale =
            (0.12 + 0.95 * turbulence * (0.6 + 0.8 * lambda_ratio)).clamp(0.05, 1.40);
        let (base_sin, base_cos) = self.phase_angle.sin_cos();

        for b in 0..BYTE_VOCAB {
            // Advance fast deterministic sub-map per byte channel
            local_chaotic_u =
                (self.effective_lambda * local_chaotic_u * (1.0 - local_chaotic_u)).fract();
            if local_chaotic_u <= 1e-5 || local_chaotic_u >= 0.99999 {
                local_chaotic_u =
                    ((b as f64 + 1.0) * 0.00390625 + next_u + (self.id as f64) * 0.097).fract();
            }

            // Couple chain's own HDC trajectory state_hv at stride offsets corresponding to byte `b`
            let hv_idx1 = (b * 31 + self.id * 13) & (HDC_DIM - 1);
            let hv_idx2 = (b * 29 + self.id * 7 + fold_shift) & (HDC_DIM - 1);
            let chain_hv_resonance = (self.state_hv.data[hv_idx1] + self.state_hv.data[hv_idx2])
                * 0.25
                * exploration_scale;

            let chaotic_perturbation = ((local_chaotic_u as f32) - 0.5) * 2.2 * exploration_scale;
            let b_norm = BYTE_PHASE_SIN[b];
            let phase_mod =
                ((base_cos as f32) - (base_sin as f32) * b_norm) * exploration_scale * 0.35;

            let wave_val =
                base_potentials[b] + chaotic_perturbation + phase_mod + chain_hv_resonance;
            self.byte_wave[b] = wave_val;
            let approx_exp = (1.0 + wave_val * 0.25).max(0.01);
            energy_sum += approx_exp * approx_exp;

            if wave_val > max_amp {
                max_amp = wave_val;
                best_b = b as u8;
            }
        }

        self.candidate_byte = best_b;
        let peak_e = (1.0 + max_amp * 0.25).max(0.01);
        self.local_coherence = ((peak_e * peak_e) / energy_sum.max(1e-6)).clamp(0.0, 1.0);
    }
}

/// `sin(b * 0.049087385)` for every byte value (constant; computed once instead of per step).
static BYTE_PHASE_SIN: std::sync::LazyLock<[f32; BYTE_VOCAB]> =
    std::sync::LazyLock::new(|| std::array::from_fn(|b| ((b as f32) * 0.049087385).sin()));

/// One cell of the chain's stretch-and-fold update in the hyperdimensional space.
#[inline(always)]
fn chaos_cell(
    stretch_gain: f32,
    phase_cos: f32,
    state_i: f32,
    ctx_i: f32,
    inertial_f: f32,
    state_f: f32,
    ctx_f: f32,
) -> f32 {
    // Stretch current trajectory + couple to active HDC context + No-Drop inertial field
    let stretched =
        stretch_gain * (0.55 * state_i + 0.30 * ctx_i + 0.10 * inertial_f + 0.05 * state_f);
    // Baker-style tent fold in [-1, 1]
    let folded = if stretched > 1.0 {
        2.0 - stretched
    } else if stretched < -1.0 {
        -2.0 - stretched
    } else {
        stretched
    };
    let v = folded + phase_cos * ctx_f;
    v / (1.0 + v.abs() * 0.35)
}

/// Telemetry & result of a 10-Chain Swarm Collapse step.
#[derive(Clone, Debug)]
pub struct SwarmCollapseResult {
    /// Emitted byte $\hat{x}_t$ produced by constructive interference across the 10 chains.
    pub emitted_byte: u8,
    /// Whether the interference exceeded the spontaneous emission threshold (constructive collapse).
    pub constructive_emission: bool,
    /// Kuramoto / phase synchronization order parameter $R_{\text{sync}} \in [0, 1]$.
    pub sync_order: f32,
    /// Shannon entropy across the 10 branch candidates $H_{\text{swarm}} \in [0, \ln(10)]$.
    pub branch_entropy: f32,
    /// Candidates proposed individually by each of the 10 chains.
    pub chain_candidates: [u8; NUM_CHAINS],
    /// Winning chain index whose trajectory aligned closest to the constructive collapse.
    pub dominant_chain: usize,
}

/// The 10-Chain Chaotic Swarm Engine ($K = 10$).
pub struct ChaosEngine {
    /// The 10 parallel deterministic chaotic chains (heap-allocated to keep stack frame small).
    pub chains: Box<[ChaoticChain; NUM_CHAINS]>,
    /// Lock-free atomic turbulence level driven by Dissonance ($\mathcal{L}_{\text{fric}}$).
    pub turbulence_level: AtomicCell<f32>,
    /// Lock-free atomic synchronization coupling $\kappa$ driven by $R_{\text{sync}}$.
    pub sync_coupling: AtomicCell<f64>,
    /// Dynamic threshold for spontaneous constructive emission.
    pub collapse_threshold: f32,
}

impl ChaosEngine {
    /// Creates a new 10-chain chaotic engine seeded from hardware nanosecond clock entropy.
    pub fn new() -> Self {
        let hw_entropy_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0x1337_C0DE_CAFE_BEEF_u128);
        Self::with_seed(hw_entropy_ns)
    }

    /// Creates the engine from a fixed seed so that runs are reproducible (`--semilla`).
    pub fn with_seed(hw_entropy_ns: u128) -> Self {

        let chains_vec: Vec<ChaoticChain> = (0..NUM_CHAINS)
            .map(|k| ChaoticChain::new(k, hw_entropy_ns))
            .collect();

        let chains: Box<[ChaoticChain; NUM_CHAINS]> = chains_vec
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!("Fixed length NUM_CHAINS == 10"));

        Self {
            chains,
            turbulence_level: AtomicCell::new(0.22),
            sync_coupling: AtomicCell::new(0.38),
            collapse_threshold: 0.42,
        }
    }

    /// Runs all 10 chaotic chains in parallel (`rayon::par_iter_mut`), computes their wave
    /// interference, emits a collapsed byte when constructive interference occurs, and folds
    /// all 9 non-dominant trajectories back into `HdcMemory` (strict **No-Drop Law**).
    pub fn step_and_collapse(
        &mut self,
        input_byte: u8,
        memory: &mut HdcMemory,
    ) -> SwarmCollapseResult {
        let base_potentials = memory.project_state_to_byte_potentials(
            &memory.active_context,
            memory.prev2_byte,
            memory.prev_byte,
        );
        self.collapse_from_potentials(input_byte, base_potentials, memory)
    }

    /// Same as [`Self::step_and_collapse`] but with the learned byte potentials already computed.
    pub fn collapse_from_potentials(
        &mut self,
        input_byte: u8,
        base_potentials: [f32; BYTE_VOCAB],
        memory: &mut HdcMemory,
    ) -> SwarmCollapseResult {

        let turbulence = self.turbulence_level.load();
        let coupling = self.sync_coupling.load();

        // Compute mean Kuramoto phase angle across all 10 chains
        let (sum_sin, sum_cos) = self.chains.iter().fold((0.0f64, 0.0f64), |(s, c), ch| {
            (s + ch.phase_angle.sin(), c + ch.phase_angle.cos())
        });
        let mean_phase = sum_sin.atan2(sum_cos).rem_euclid(std::f64::consts::TAU);

        let active_ctx_ref = &memory.active_context;
        let inertial_ref = &memory.global_inertial_field;

        // The 10 chains are independent trajectories. They run one after another: measured
        // with `logos medir`, Rayon thread coordination cost more than it saved (Rayon por cadena: 112 µs; en dos mitades: ~95 µs; secuencial: ~78 µs).
        for chain in self.chains.iter_mut() {
            chain.stretch_and_fold(
                input_byte,
                active_ctx_ref,
                inertial_ref,
                &base_potentials,
                turbulence,
                mean_phase,
                coupling,
            );
        }

        // Compute Kuramoto Phase Order Parameter + Vote Consensus across the 10 chains
        let mut vote_counts = [0u8; BYTE_VOCAB];
        let mut chain_candidates = [b' '; NUM_CHAINS];
        let mut phase_sin = 0.0f64;
        let mut phase_cos = 0.0f64;

        for (k, ch) in self.chains.iter().enumerate() {
            chain_candidates[k] = ch.candidate_byte;
            vote_counts[ch.candidate_byte as usize] += 1;
            phase_sin += ch.phase_angle.sin();
            phase_cos += ch.phase_angle.cos();
        }

        let kuramoto_r =
            ((phase_sin * phase_sin + phase_cos * phase_cos).sqrt() / (NUM_CHAINS as f64)) as f32;

        // Compute Shannon Entropy of the 10 branch votes ($H_{\text{swarm}}$)
        let mut branch_entropy = 0.0f32;
        let mut max_votes = 0u8;
        for &count in &vote_counts {
            if count > 0 {
                if count > max_votes {
                    max_votes = count;
                }
                let p = (count as f32) / (NUM_CHAINS as f32);
                branch_entropy -= p * p.ln();
            }
        }
        let vote_consensus = (max_votes as f32) / (NUM_CHAINS as f32);

        // Constructive Wave Interference across all 10 chains:
        // Ψ_total(b) = | ∑_{k=1}^{10} ψ_k(b) · e^{i θ_k} |
        let mut constructive_spectrum = [0.0f32; BYTE_VOCAB];
        let mut best_byte = 0u8;
        let mut best_interference = f32::NEG_INFINITY;

        // Each chain's phase does not depend on the byte: compute its sin/cos once.
        let phases: [(f32, f32); NUM_CHAINS] = std::array::from_fn(|k| {
            let (s, c) = self.chains[k].phase_angle.sin_cos();
            (s as f32, c as f32)
        });
        for b in 0..BYTE_VOCAB {
            let mut real_sum = 0.0f32;
            let mut imag_sum = 0.0f32;
            let mut linear_sum = 0.0f32;
            for (ch, &(s, c)) in self.chains.iter().zip(phases.iter()) {
                let amp = ch.byte_wave[b];
                real_sum += amp * c;
                imag_sum += amp * s;
                linear_sum += amp;
            }
            let coherent_mag = (real_sum * real_sum + imag_sum * imag_sum).sqrt() / (NUM_CHAINS as f32);
            let mean_amp = linear_sum / (NUM_CHAINS as f32);
            let total_score = 0.65 * mean_amp + 0.35 * coherent_mag;
            constructive_spectrum[b] = total_score;
            if total_score > best_interference {
                best_interference = total_score;
                best_byte = b as u8;
            }
        }

        // Combined Synchronization Order R_sync in [0, 1]
        let sync_order = (0.45 * kuramoto_r + 0.55 * vote_consensus).clamp(0.0, 1.0);
        let constructive_emission = sync_order >= self.collapse_threshold;

        // Identify the winning chain that most strongly contributed to `best_byte`
        let mut dominant_chain = 0usize;
        let mut max_chain_contrib = f32::NEG_INFINITY;
        for (k, ch) in self.chains.iter().enumerate() {
            if ch.byte_wave[best_byte as usize] > max_chain_contrib {
                max_chain_contrib = ch.byte_wave[best_byte as usize];
                dominant_chain = k;
            }
        }

        // **NO-DROP LAW ENFORCEMENT:**
        // Fold the 9 non-dominant chaotic trajectories into HdcMemory's global inertial field
        // so that no trajectory is ever dropped or wasted.
        for (k, ch) in self.chains.iter().enumerate() {
            if k != dominant_chain {
                memory.absorb_discarded_state(&ch.state_hv, 0.0025);
            }
        }

        SwarmCollapseResult {
            emitted_byte: best_byte,
            constructive_emission,
            sync_order,
            branch_entropy,
            chain_candidates,
            dominant_chain,
        }
    }

    /// Modulates the internal chaotic dynamics according to the three Vital Forces:
    /// - High $\mathcal{L}_{\text{fric}}$ (Dissonance) -> injects turbulence so the 10 chains diverge and search.
    /// - High $R_{\text{sync}}$ (Comprehension/Speech) -> increases inter-chain phase coupling to crystallize.
    /// - High $R_{\text{cur}}$ (Epistemic Curiosity) -> maintains poised edge-of-chaos sensitivity.
    pub fn modulate_vital_forces(&self, friction_loss: f32, curiosity_reward: f32, sync_reward: f32) {
        let prev_turb = self.turbulence_level.load();
        // Friction injects turbulence; synchronization damps turbulence toward ordered flow
        let target_turb = (0.06 + 0.55 * friction_loss + 0.12 * curiosity_reward - 0.30 * sync_reward)
            .clamp(0.03, 0.85);
        let new_turb = 0.85 * prev_turb + 0.15 * target_turb;
        self.turbulence_level.store(new_turb);

        let prev_coupling = self.sync_coupling.load();
        let target_coupling =
            (0.25 + 0.70 * (sync_reward as f64) - 0.35 * (friction_loss as f64)).clamp(0.10, 0.95);
        self.sync_coupling
            .store(0.88 * prev_coupling + 0.12 * target_coupling);
    }
}
