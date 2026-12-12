//! CLI smoke tests for `rustral train pretrain|sft|lora` and `rustral lora merge`.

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

fn write_synthetic_pretrain_jsonl(path: &Path, lines: usize) {
    let mut f = File::create(path).unwrap();
    for i in 0..lines {
        writeln!(
            f,
            r#"{{"text": "Rustral sample number {i}: hello world from synthetic pretraining corpus."}}"#
        )
        .unwrap();
    }
}

fn write_synthetic_sft_jsonl(path: &Path, lines: usize) {
    let mut f = File::create(path).unwrap();
    for i in 0..lines {
        writeln!(
            f,
            r#"{{"conversations": [{{"role": "user", "content": "Say hello for case {i}."}}, {{"role": "assistant", "content": "Hello! Case {i} completed."}}]}}"#
        )
        .unwrap();
    }
}

#[test]
fn cli_pretrain_sft_resume_and_lora_merge_smoke() {
    let tmp = TempDir::new().unwrap();
    let work = tmp.path();
    let tok_dir = fixtures_dir();

    let pretrain_jsonl = work.join("pretrain.jsonl");
    let sft_jsonl = work.join("sft.jsonl");
    write_synthetic_pretrain_jsonl(&pretrain_jsonl, 200);
    write_synthetic_sft_jsonl(&sft_jsonl, 40);

    // 1. `rustral train pretrain` on 200-line synthetic jsonl with tiny config for 5 steps.
    let pretrain_out = Command::new(rustral_bin())
        .args([
            "train",
            "pretrain",
            "--data",
            pretrain_jsonl.to_str().unwrap(),
            "--tokenizer",
            tok_dir.to_str().unwrap(),
            "--out",
            work.to_str().unwrap(),
            "--hidden-size",
            "32",
            "--layers",
            "2",
            "--max-seq-len",
            "32",
            "--batch-size",
            "4",
            "--accum-steps",
            "1",
            "--epochs",
            "1",
            "--max-steps",
            "5",
            "--save-interval",
            "5",
            "--log-interval",
            "1",
            "--device",
            "cpu",
            "--dtype",
            "f32",
        ])
        .output()
        .unwrap();
    assert!(
        pretrain_out.status.success(),
        "pretrain failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&pretrain_out.stdout),
        String::from_utf8_lossy(&pretrain_out.stderr)
    );

    let pretrain_weights = work.join("out").join("pretrain_32.safetensors");
    let pretrain_resume = work.join("checkpoints").join("pretrain_32_resume");
    assert!(
        pretrain_weights.exists(),
        "expected {}",
        pretrain_weights.display()
    );
    assert!(pretrain_resume.join("state.json").exists());
    assert!(pretrain_resume.join("optimizer.safetensors").exists());
    assert!(pretrain_resume.join("weights.safetensors").exists());
    assert!(
        !pretrain_resume.join("pretrain_32.safetensors").exists(),
        "resume dir must not duplicate out/*.safetensors"
    );
    let pretrain_state: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(pretrain_resume.join("state.json")).unwrap())
            .unwrap();
    assert_eq!(pretrain_state["step"].as_u64(), Some(5));

    // 2. `rustral train sft` for 3 steps initialized from pretrain weights, then `sft --resume`
    // to step 5.
    let sft_1 = Command::new(rustral_bin())
        .args([
            "train",
            "sft",
            "--data",
            sft_jsonl.to_str().unwrap(),
            "--tokenizer",
            tok_dir.to_str().unwrap(),
            "--out",
            work.to_str().unwrap(),
            "--from-weight",
            pretrain_weights.to_str().unwrap(),
            "--hidden-size",
            "32",
            "--layers",
            "2",
            "--max-seq-len",
            "48",
            "--batch-size",
            "4",
            "--accum-steps",
            "1",
            "--epochs",
            "2",
            "--max-steps",
            "3",
            "--save-interval",
            "3",
            "--log-interval",
            "1",
            "--device",
            "cpu",
            "--dtype",
            "f32",
        ])
        .output()
        .unwrap();
    assert!(
        sft_1.status.success(),
        "sft initial run failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&sft_1.stdout),
        String::from_utf8_lossy(&sft_1.stderr)
    );

    let sft_resume = work.join("checkpoints").join("full_sft_32_resume");
    let sft_state_1: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(sft_resume.join("state.json")).unwrap()).unwrap();
    assert_eq!(sft_state_1["step"].as_u64(), Some(3));

    let sft_2 = Command::new(rustral_bin())
        .args([
            "train",
            "sft",
            "--resume",
            "--data",
            sft_jsonl.to_str().unwrap(),
            "--tokenizer",
            tok_dir.to_str().unwrap(),
            "--out",
            work.to_str().unwrap(),
            "--hidden-size",
            "32",
            "--layers",
            "2",
            "--max-seq-len",
            "48",
            "--batch-size",
            "4",
            "--accum-steps",
            "1",
            "--epochs",
            "2",
            "--max-steps",
            "5",
            "--save-interval",
            "5",
            "--log-interval",
            "1",
            "--device",
            "cpu",
            "--dtype",
            "f32",
        ])
        .output()
        .unwrap();
    assert!(
        sft_2.status.success(),
        "sft --resume failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&sft_2.stdout),
        String::from_utf8_lossy(&sft_2.stderr)
    );
    let sft_state_2: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(sft_resume.join("state.json")).unwrap()).unwrap();
    assert_eq!(sft_state_2["step"].as_u64(), Some(5));
    assert!(work.join("out").join("full_sft_32.safetensors").exists());

    // 3. `rustral train lora` + `rustral lora merge`.
    let lora_run = Command::new(rustral_bin())
        .args([
            "train",
            "lora",
            "--data",
            sft_jsonl.to_str().unwrap(),
            "--tokenizer",
            tok_dir.to_str().unwrap(),
            "--out",
            work.to_str().unwrap(),
            "--from-weight",
            pretrain_weights.to_str().unwrap(),
            "--hidden-size",
            "32",
            "--layers",
            "2",
            "--max-seq-len",
            "48",
            "--batch-size",
            "4",
            "--accum-steps",
            "1",
            "--epochs",
            "1",
            "--max-steps",
            "2",
            "--save-interval",
            "2",
            "--lora-rank",
            "4",
            "--device",
            "cpu",
            "--dtype",
            "f32",
        ])
        .output()
        .unwrap();
    assert!(
        lora_run.status.success(),
        "lora train failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&lora_run.stdout),
        String::from_utf8_lossy(&lora_run.stderr)
    );

    let lora_weights = work.join("out").join("lora_32.safetensors");
    let merged_weights = work.join("out").join("merged_32.safetensors");
    assert!(lora_weights.exists());

    let merge_run = Command::new(rustral_bin())
        .args([
            "lora",
            "merge",
            "--base",
            pretrain_weights.to_str().unwrap(),
            "--lora",
            lora_weights.to_str().unwrap(),
            "--out",
            merged_weights.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        merge_run.status.success(),
        "lora merge failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&merge_run.stdout),
        String::from_utf8_lossy(&merge_run.stderr)
    );
    assert!(merged_weights.exists());
}
