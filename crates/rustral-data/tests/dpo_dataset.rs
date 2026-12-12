//! Integration tests for `DpoDataset`, `DpoLoader`, `PromptDataset`, and `PromptLoader`.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use serde_json::json;
use tempfile::tempdir;

use rustral_data::{
    DpoConfig, DpoDataset, DpoLoader, EpochSampler, PromptConfig, PromptDataset, PromptLoader,
};
use rustral_tokenizer::RustralTokenizer;

fn load_tokenizer() -> Arc<RustralTokenizer> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("fixtures");
    Arc::new(RustralTokenizer::from_dir(dir).expect("load fixture tokenizer"))
}

#[test]
fn dpo_dataset_masks_assistant_only_and_drops_overlong_pairs() {
    let tok = load_tokenizer();
    let dir = tempdir().unwrap();
    let jsonl = dir.path().join("dpo.jsonl");

    let valid_pair = json!({
        "chosen": [
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "content": "4"}
        ],
        "rejected": [
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "content": "5"}
        ]
    });
    let overlong_prompt = "word ".repeat(80);
    let overlong_pair = json!({
        "chosen": [
            {"role": "user", "content": overlong_prompt},
            {"role": "assistant", "content": "short answer"}
        ],
        "rejected": [
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "content": "wrong"}
        ]
    });
    fs::write(&jsonl, format!("{valid_pair}\n{overlong_pair}\n")).unwrap();

    let mut cfg = DpoConfig::new(40);
    cfg.remove_empty_think = Some(true);
    let ds = DpoDataset::new(&jsonl, Arc::clone(&tok), cfg).unwrap();
    assert_eq!(ds.len(), 2);

    let sample = ds.get(0).unwrap().expect("valid pair should be emitted");
    assert_eq!(sample.x_chosen.len(), 39);
    assert_eq!(sample.y_chosen.len(), 39);
    assert_eq!(sample.mask_chosen.len(), 39);
    assert!(sample.mask_chosen.contains(&1));
    assert!(sample.mask_rejected.contains(&1));
    // Prompt prefix must be masked out (0).
    assert_eq!(sample.mask_chosen[0], 0);
    assert_eq!(sample.mask_rejected[0], 0);

    let dropped = ds.get(1).unwrap();
    assert!(dropped.is_none(), "overlong pair must be dropped");

    let stats = ds.stats().unwrap();
    assert_eq!(stats.total_seen, 2);
    assert_eq!(stats.emitted, 1);
    assert_eq!(stats.dropped_no_supervision, 1);

    // DpoLoader transparently skips the dropped pair and emits a batch of size 1.
    ds.reset_stats().unwrap();
    let sampler = EpochSampler::new(ds.len(), 2, 42, 0, false).unwrap();
    let mut loader = DpoLoader::new(&ds, sampler, false);
    let batch = loader.next().unwrap().unwrap();
    assert_eq!(batch.dims().unwrap(), (1, 39));
    assert!(loader.next().is_none());
}

#[test]
fn prompt_dataset_supports_prompt_and_conversation_records() {
    let tok = load_tokenizer();
    let dir = tempdir().unwrap();
    let jsonl = dir.path().join("prompts.jsonl");

    let raw_prompt = json!({"prompt": "What is 6 + 7?"});
    let conv_prompt = json!({
        "conversations": [
            {"role": "user", "content": "Compute 3 * 4."},
            {"role": "assistant", "content": "12"}
        ]
    });
    fs::write(&jsonl, format!("{raw_prompt}\n{conv_prompt}\n")).unwrap();

    let cfg = PromptConfig::new(64);
    let ds = PromptDataset::new(&jsonl, Arc::clone(&tok), cfg).unwrap();
    assert_eq!(ds.len(), 2);

    let p0 = ds.get_for_epoch(0, 0).unwrap();
    assert_eq!(p0.prompt_text, "What is 6 + 7?");
    assert!(!p0.prompt_ids.is_empty());

    let p1 = ds.get_for_epoch(1, 0).unwrap();
    assert!(p1.prompt_text.contains("Compute 3 * 4."));
    assert!(
        !p1.prompt_text.contains("12"),
        "assistant answer must be stripped"
    );

    let sampler = EpochSampler::new(ds.len(), 2, 7, 0, false).unwrap();
    let mut loader = PromptLoader::new(&ds, sampler, false);
    let batch = loader.next().unwrap().unwrap();
    assert_eq!(batch.prompts.len(), 2);
}
