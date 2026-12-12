//! CLI smoke tests (3 steps each) for `rustral train dpo|distill|grpo`.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use tempfile::TempDir;

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("fixtures")
}

fn rustral_bin() -> &'static str {
    env!("CARGO_BIN_EXE_rustral")
}

fn write_dpo_jsonl(path: &Path, lines: usize) {
    let mut f = File::create(path).unwrap();
    for i in 0..lines {
        writeln!(
            f,
            r#"{{"chosen":[{{"role":"user","content":"Question {i}?"}},{{"role":"assistant","content":"Good helpful answer {i}."}}],"rejected":[{{"role":"user","content":"Question {i}?"}},{{"role":"assistant","content":"Bad answer {i}."}}]}}"#
        )
        .unwrap();
    }
}

fn write_sft_jsonl(path: &Path, lines: usize) {
    let mut f = File::create(path).unwrap();
    for i in 0..lines {
        writeln!(
            f,
            r#"{{"conversations":[{{"role":"user","content":"Compute {i} + 1."}},{{"role":"assistant","content":"The result is {next}."}}]}}"#,
            next = i + 1
        )
        .unwrap();
    }
}

fn write_prompt_jsonl(path: &Path, lines: usize) {
    let mut f = File::create(path).unwrap();
    for i in 0..lines {
        writeln!(f, r#"{{"prompt":"What is {i} + 2?"}}"#).unwrap();
    }
}

#[test]
fn cli_dpo_distill_and_grpo_3_step_smoke() {
    let tmp = TempDir::new().unwrap();
    let work = tmp.path();
    let tok_dir = fixtures_dir();

    let dpo_jsonl = work.join("dpo.jsonl");
    let sft_jsonl = work.join("sft.jsonl");
    let prompts_jsonl = work.join("prompts.jsonl");
    write_dpo_jsonl(&dpo_jsonl, 16);
    write_sft_jsonl(&sft_jsonl, 16);
    write_prompt_jsonl(&prompts_jsonl, 16);

    // 1. `rustral train dpo` (3 steps with --ref-cache bf16).
    let dpo_out = Command::new(rustral_bin())
        .args([
            "train",
            "dpo",
            "--data",
            dpo_jsonl.to_str().unwrap(),
            "--tokenizer",
            tok_dir.to_str().unwrap(),
            "--out",
            work.to_str().unwrap(),
            "--hidden-size",
            "32",
            "--layers",
            "1",
            "--max-seq-len",
            "32",
            "--batch-size",
            "2",
            "--epochs",
            "1",
            "--max-steps",
            "3",
            "--save-interval",
            "3",
            "--log-interval",
            "1",
            "--beta",
            "0.1",
            "--ref-cache",
            "bf16",
            "--logprob-chunk",
            "16",
            "--device",
            "cpu",
            "--dtype",
            "f32",
        ])
        .output()
        .unwrap();
    assert!(
        dpo_out.status.success(),
        "dpo smoke failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&dpo_out.stdout),
        String::from_utf8_lossy(&dpo_out.stderr)
    );
    assert!(work.join("out").join("dpo_32.safetensors").exists());
    let dpo_state: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(
            work.join("checkpoints")
                .join("dpo_32_resume")
                .join("state.json"),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(dpo_state["step"].as_u64(), Some(3));

    // 2. `rustral train distill` (3 steps, larger teacher -> smaller student).
    let distill_out = Command::new(rustral_bin())
        .args([
            "train",
            "distill",
            "--data",
            sft_jsonl.to_str().unwrap(),
            "--tokenizer",
            tok_dir.to_str().unwrap(),
            "--out",
            work.to_str().unwrap(),
            "--hidden-size",
            "32",
            "--layers",
            "1",
            "--teacher-hidden-size",
            "48",
            "--teacher-layers",
            "2",
            "--max-seq-len",
            "32",
            "--batch-size",
            "2",
            "--epochs",
            "1",
            "--max-steps",
            "3",
            "--save-interval",
            "3",
            "--log-interval",
            "1",
            "--alpha",
            "0.5",
            "--temperature",
            "1.5",
            "--logprob-chunk",
            "16",
            "--device",
            "cpu",
            "--dtype",
            "f32",
        ])
        .output()
        .unwrap();
    assert!(
        distill_out.status.success(),
        "distill smoke failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&distill_out.stdout),
        String::from_utf8_lossy(&distill_out.stderr)
    );
    assert!(work.join("out").join("full_dist_32.safetensors").exists());

    // 3. `rustral train grpo` (3 steps, GRPO loss with arithmetic reward).
    let grpo_out = Command::new(rustral_bin())
        .args([
            "train",
            "grpo",
            "--data",
            prompts_jsonl.to_str().unwrap(),
            "--tokenizer",
            tok_dir.to_str().unwrap(),
            "--out",
            work.to_str().unwrap(),
            "--hidden-size",
            "32",
            "--layers",
            "1",
            "--max-seq-len",
            "16",
            "--max-gen-len",
            "4",
            "--num-generations",
            "2",
            "--batch-size",
            "2",
            "--epochs",
            "1",
            "--max-steps",
            "3",
            "--save-interval",
            "3",
            "--log-interval",
            "1",
            "--loss-type",
            "grpo",
            "--reward",
            "arithmetic,length",
            "--logprob-chunk",
            "8",
            "--device",
            "cpu",
            "--dtype",
            "f32",
        ])
        .output()
        .unwrap();
    assert!(
        grpo_out.status.success(),
        "grpo smoke failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&grpo_out.stdout),
        String::from_utf8_lossy(&grpo_out.stderr)
    );
    assert!(work.join("out").join("grpo_32.safetensors").exists());

    // 4. `rustral train grpo --loss-type cispo` (3 steps).
    let cispo_out = Command::new(rustral_bin())
        .args([
            "train",
            "grpo",
            "--name",
            "cispo_32",
            "--data",
            prompts_jsonl.to_str().unwrap(),
            "--tokenizer",
            tok_dir.to_str().unwrap(),
            "--out",
            work.to_str().unwrap(),
            "--hidden-size",
            "32",
            "--layers",
            "1",
            "--max-seq-len",
            "16",
            "--max-gen-len",
            "4",
            "--num-generations",
            "2",
            "--batch-size",
            "2",
            "--epochs",
            "1",
            "--max-steps",
            "3",
            "--save-interval",
            "3",
            "--loss-type",
            "cispo",
            "--reward",
            "format",
            "--device",
            "cpu",
            "--dtype",
            "f32",
        ])
        .output()
        .unwrap();
    assert!(
        cispo_out.status.success(),
        "cispo smoke failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&cispo_out.stdout),
        String::from_utf8_lossy(&cispo_out.stderr)
    );
    assert!(work.join("out").join("cispo_32.safetensors").exists());
}
