//! CLI integration tests for `tokenizer`, `data stats`, `convert`, `doctor`, `completions`,
//! `--version`, `--log-level`, and error exit codes.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use rustral_model::{RustralConfig, RustralModel};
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

#[test]
fn cli_data_stats_reports_dropped_no_supervision_and_malformed_lines() {
    let tmp = TempDir::new().unwrap();
    let jsonl = tmp.path().join("sft_mixed.jsonl");
    let mut f = File::create(&jsonl).unwrap();

    // Line 1: valid short SFT sample.
    writeln!(
        f,
        r#"{{"conversations": [{{"role": "user", "content": "Hi"}}, {{"role": "assistant", "content": "Hello!"}}]}}"#
    )
    .unwrap();

    // Line 2: over-long user message that pushes the assistant reply past max_seq_len=32.
    let long_prompt = "long prompt filler text ".repeat(30);
    writeln!(
        f,
        r#"{{"conversations": [{{"role": "user", "content": "{long_prompt}"}}, {{"role": "assistant", "content": "Reply"}} ]}}"#
    )
    .unwrap();

    // Line 3: malformed JSON line.
    writeln!(f, "{{not valid json").unwrap();

    let out = Command::new(rustral_bin())
        .args([
            "data",
            "stats",
            "--file",
            jsonl.to_str().unwrap(),
            "--tokenizer",
            fixtures_dir().to_str().unwrap(),
            "--mode",
            "sft",
            "--max-seq-len",
            "32",
            "--add-system-ratio",
            "0.0",
        ])
        .output()
        .unwrap();

    assert!(
        out.status.success(),
        "data stats failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("dropped_no_supervision=1"),
        "expected dropped_no_supervision=1 in:\n{stdout}"
    );
    assert!(
        stdout.contains("malformed=1"),
        "expected malformed=1 in:\n{stdout}"
    );
    assert!(
        stdout.contains("malformed_lines=[3]"),
        "expected malformed_lines=[3] in:\n{stdout}"
    );
}

#[test]
fn cli_tokenizer_train_and_encode() {
    let tmp = TempDir::new().unwrap();
    let corpus = tmp.path().join("corpus.jsonl");
    let mut f = File::create(&corpus).unwrap();
    for i in 0..40 {
        writeln!(
            f,
            r#"{{"text": "Rustral Network trains fast byte-level BPE tokenizers in Rust {i}."}}"#
        )
        .unwrap();
    }

    let tok_out = tmp.path().join("trained_tok");
    let train_out = Command::new(rustral_bin())
        .args([
            "tokenizer",
            "train",
            "--input",
            corpus.to_str().unwrap(),
            "--vocab-size",
            "320",
            "--out",
            tok_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        train_out.status.success(),
        "tokenizer train failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&train_out.stdout),
        String::from_utf8_lossy(&train_out.stderr)
    );
    assert!(tok_out.join("tokenizer.json").is_file());
    assert!(tok_out.join("tokenizer_config.json").is_file());

    let enc_out = Command::new(rustral_bin())
        .args([
            "tokenizer",
            "encode",
            "Rustral Network",
            "--tokenizer",
            tok_out.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        enc_out.status.success(),
        "tokenizer encode failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&enc_out.stdout),
        String::from_utf8_lossy(&enc_out.stderr)
    );
    let parsed: serde_json::Value =
        serde_json::from_slice(&enc_out.stdout).expect("valid json from tokenizer encode");
    assert!(parsed["count"].as_u64().unwrap() > 0);
}

#[test]
fn cli_convert_roundtrip_matches_fixture_logits() {
    let tmp = TempDir::new().unwrap();
    let dense_dir = fixtures_dir().join("dense");
    let out_f32 = tmp.path().join("converted.safetensors");
    let out_f16 = tmp.path().join("converted_f16.safetensors");

    let run = Command::new(rustral_bin())
        .args([
            "convert",
            "--from-hf",
            dense_dir.to_str().unwrap(),
            "--out",
            out_f32.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "convert failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );

    let cfg: RustralConfig =
        serde_json::from_str(&fs::read_to_string(dense_dir.join("config.json")).unwrap()).unwrap();
    let io =
        candle_core::safetensors::load(dense_dir.join("io.safetensors"), &Device::Cpu).unwrap();
    let input_ids = &io["input_ids"];

    let orig_vb = VarBuilder::from_buffered_safetensors(
        fs::read(dense_dir.join("weights.safetensors")).unwrap(),
        DType::F32,
        &Device::Cpu,
    )
    .unwrap();
    let orig_logits = RustralModel::new(&cfg, orig_vb)
        .unwrap()
        .forward(input_ids, None, None, false)
        .unwrap()
        .logits;

    let conv_vb = VarBuilder::from_buffered_safetensors(
        fs::read(&out_f32).unwrap(),
        DType::F32,
        &Device::Cpu,
    )
    .unwrap();
    let conv_logits = RustralModel::new(&cfg, conv_vb)
        .unwrap()
        .forward(input_ids, None, None, false)
        .unwrap()
        .logits;

    let diff: f32 = (&orig_logits - &conv_logits)
        .unwrap()
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    assert_eq!(diff, 0.0, "converted weights must give identical logits");

    // Also verify `--to-f16` flag via CLI.
    let run_f16 = Command::new(rustral_bin())
        .args([
            "convert",
            "--from-safetensors",
            out_f32.to_str().unwrap(),
            "--to-f16",
            "--out",
            out_f16.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(run_f16.status.success());
    let loaded = candle_core::safetensors::load(&out_f16, &Device::Cpu).unwrap();
    assert!(loaded.values().all(|t: &Tensor| t.dtype() == DType::F16));
}

#[test]
fn cli_version_doctor_completions_and_error_exit_codes() {
    // 1. --version includes crate version and feature flags.
    let ver = Command::new(rustral_bin())
        .arg("--version")
        .output()
        .unwrap();
    assert!(ver.status.success());
    let ver_str = String::from_utf8_lossy(&ver.stdout);
    assert!(
        ver_str.contains(env!("CARGO_PKG_VERSION")),
        "missing version in: {ver_str}"
    );
    assert!(
        ver_str.contains("cuda="),
        "missing cuda feature in: {ver_str}"
    );
    assert!(
        ver_str.contains("metal="),
        "missing metal feature in: {ver_str}"
    );
    assert!(
        ver_str.contains("mkl="),
        "missing mkl feature in: {ver_str}"
    );

    // 2. doctor prints devices, dtype support, and GFLOPS.
    let doc = Command::new(rustral_bin())
        .args([
            "--log-level",
            "error",
            "doctor",
            "--device",
            "cpu",
            "--bench-ms",
            "50",
            "--matmul-size",
            "64",
        ])
        .output()
        .unwrap();
    assert!(
        doc.status.success(),
        "doctor failed:\nstderr: {}",
        String::from_utf8_lossy(&doc.stderr)
    );
    let doc_str = String::from_utf8_lossy(&doc.stdout);
    assert!(doc_str.contains("cpu: available"));
    assert!(doc_str.contains("dtype_support"));
    assert!(doc_str.contains("GFLOPS"));

    // 3. completions for powershell, bash, zsh.
    for (shell, marker) in [
        ("powershell", "Register-ArgumentCompleter"),
        ("bash", "complete -F _rustral rustral"),
        ("zsh", "#compdef rustral"),
    ] {
        let comp = Command::new(rustral_bin())
            .args(["completions", shell])
            .output()
            .unwrap();
        assert!(comp.status.success(), "completions {shell} failed");
        let text = String::from_utf8_lossy(&comp.stdout);
        assert!(
            text.contains(marker),
            "expected '{marker}' in {shell} completions"
        );
    }

    // 4. Bad flag -> exit code 2 and message on stderr.
    let bad = Command::new(rustral_bin())
        .arg("--this-flag-does-not-exist")
        .output()
        .unwrap();
    assert_eq!(bad.status.code(), Some(2));
    assert!(!String::from_utf8_lossy(&bad.stderr).trim().is_empty());

    // 5. Runtime error -> non-zero exit code with single-line error (no panic/backtrace).
    let tmp = TempDir::new().unwrap();
    let missing = Command::new(rustral_bin())
        .args([
            "convert",
            "--from-safetensors",
            tmp.path()
                .join("does_not_exist.safetensors")
                .to_str()
                .unwrap(),
            "--out",
            tmp.path().join("out.safetensors").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!missing.status.success());
    let stderr = String::from_utf8_lossy(&missing.stderr);
    let lines: Vec<&str> = stderr.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 1, "expected one-line error, got:\n{stderr}");
    assert!(lines[0].starts_with("error:"), "got: {}", lines[0]);
    assert!(!stderr.contains("panicked at"));
}
