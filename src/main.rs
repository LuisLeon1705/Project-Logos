pub mod chaos_engine;
pub mod conversation_corpus;
pub mod hdc_memory;
pub mod snake_corpus;
pub mod trainer;

use anyhow::Result;
use candle_core::Device;
use chaos_engine::ChaosEngine;
use hdc_memory::HdcMemory;
use std::env;
use std::path::PathBuf;
use trainer::{CurriculumMode, LogosTrainer, TrainerConfig};

fn select_compute_device() -> Device {
    #[cfg(feature = "cuda")]
    {
        if let Ok(dev) = Device::new_cuda(0) {
            println!("[Hardware] Using CUDA GPU Device 0 (< 8 GB VRAM profile active)");
            return dev;
        }
    }
    println!(
        "[Hardware] Using Lock-Free Rayon + Candle Host Device (64-Bit f64 Core | 384-Bit Context | ~430 MB RAM)"
    );
    Device::Cpu
}

fn parse_cli_args() -> TrainerConfig {
    let mut cfg = TrainerConfig::default();

    let args: Vec<String> = env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--hf" => {
                cfg.try_hf_hub = true;
            }
            "--offline" => {
                cfg.try_hf_hub = false;
            }
            "--reset" => {
                cfg.reset_checkpoint = true;
            }
            "--write-snake" => {
                cfg.write_snake_now = true;
            }
            "--chat" => {
                cfg.interactive_chat = true;
            }
            "--ask" if i + 1 < args.len() => {
                cfg.ask_query = Some(args[i + 1].clone());
                i += 1;
            }
            "--curriculum" if i + 1 < args.len() => {
                cfg.curriculum = match args[i + 1].to_lowercase().as_str() {
                    "chat" | "conversation" | "conversational" | "assistant" | "skills" => {
                        CurriculumMode::ConversationalAndCode
                    }
                    "snake" => CurriculumMode::SnakeProgram,
                    "rust" | "code" => CurriculumMode::RustCodeOnly,
                    "stories" | "lang" => CurriculumMode::NaturalLanguageOnly,
                    _ => CurriculumMode::HybridLanguageAndCode,
                };
                i += 1;
            }
            "--prompt" if i + 1 < args.len() => {
                cfg.custom_prompt = Some(args[i + 1].clone());
                i += 1;
            }
            "--checkpoint" if i + 1 < args.len() => {
                cfg.checkpoint_path = PathBuf::from(&args[i + 1]);
                i += 1;
            }
            "--save-interval" if i + 1 < args.len() => {
                if let Ok(si) = args[i + 1].parse::<usize>() {
                    cfg.checkpoint_interval = si.max(100);
                }
                i += 1;
            }
            "--repo" if i + 1 < args.len() => {
                cfg.hf_dataset_repo = args[i + 1].clone();
                cfg.try_hf_hub = true;
                i += 1;
            }
            "--hf-file" if i + 1 < args.len() => {
                cfg.hf_filename = args[i + 1].clone();
                cfg.try_hf_hub = true;
                i += 1;
            }
            "--file" if i + 1 < args.len() => {
                cfg.local_file = Some(PathBuf::from(&args[i + 1]));
                i += 1;
            }
            "--steps" if i + 1 < args.len() => {
                if let Ok(s) = args[i + 1].parse::<usize>() {
                    cfg.max_steps = s;
                }
                i += 1;
            }
            "--interval" if i + 1 < args.len() => {
                if let Ok(iv) = args[i + 1].parse::<usize>() {
                    cfg.telemetry_interval = iv.max(1);
                }
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }
    cfg
}

fn main() -> Result<()> {
    let config = parse_cli_args();
    let device = select_compute_device();

    let memory = HdcMemory::new(device)?;
    let chaos = ChaosEngine::new();
    let mut trainer = LogosTrainer::new(config, memory, chaos);

    trainer.run_streaming_loop()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chaos_engine::NUM_CHAINS;
    use crate::hdc_memory::HDC_DIM;

    #[test]
    fn test_no_drop_law_and_hdc_dimensions() -> Result<()> {
        let mut memory = HdcMemory::new(Device::Cpu)?;
        assert_eq!(memory.global_inertial_field.data.len(), HDC_DIM);
        assert_eq!(memory.absorbed_ghost_states, 0);

        let mut chaos = ChaosEngine::new();
        assert_eq!(chaos.chains.len(), NUM_CHAINS);

        let _res = chaos.step_and_collapse(b'A', &mut memory);
        assert_eq!(memory.absorbed_ghost_states, (NUM_CHAINS - 1) as u64);
        assert!(memory.global_inertial_field.norm() > 0.0);
        Ok(())
    }

    #[test]
    fn test_checkpoint_save_and_load() -> Result<()> {
        let mut mem1 = HdcMemory::new(Device::Cpu)?;
        for &b in b"fn add(a: i32, b: i32) -> i32 { a + b }" {
            mem1.read_byte(b);
        }
        let ckpt_path = PathBuf::from("checkpoints/test_brain_unit.bin");
        mem1.save_checkpoint(&ckpt_path)?;

        let mut mem2 = HdcMemory::new(Device::Cpu)?;
        mem2.load_checkpoint(&ckpt_path)?;
        let _ = std::fs::remove_file(&ckpt_path);

        assert_eq!(mem1.total_steps_trained, mem2.total_steps_trained);
        assert_eq!(mem1.absorbed_ghost_states, mem2.absorbed_ghost_states);
        assert_eq!(mem1.history, mem2.history);
        Ok(())
    }
}
