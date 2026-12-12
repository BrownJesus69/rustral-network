//! Integration tests for `JsonlIndex`, `EpochSampler`, and `train_bpe`.

use std::fs;

use serde_json::json;
use tempfile::tempdir;

use rustral_data::{DataError, EpochSampler, JsonlIndex};
use rustral_tokenizer::train_bpe;

#[test]
fn jsonl_index_random_access_cache_and_malformed_line_reporting() {
    let dir = tempdir().expect("tempdir");
    let path = dir.path().join("records_1000.jsonl");
    let mut content = String::new();
    for i in 0..1000 {
        content.push_str(&format!("{{\"id\": {i}, \"text\": \"row-{i}\"}}\n"));
    }
    fs::write(&path, content).expect("write 1000 lines");

    // Build with .idx cache and reopen from cache.
    let idx1 = JsonlIndex::open_with_cache(&path, true).expect("build cached index");
    assert_eq!(idx1.len(), 1000);
    assert!(JsonlIndex::cache_path(&path).exists());

    let idx2 = JsonlIndex::open_with_cache(&path, true).expect("load cached index");
    assert_eq!(idx2.len(), 1000);
    for target in [0usize, 1, 42, 517, 999] {
        let rec = idx2.get(target).expect("get record");
        assert_eq!(rec["id"], json!(target));
        assert_eq!(rec["text"], json!(format!("row-{target}")));
    }

    // Malformed line must report exact 1-based line number.
    let bad_path = dir.path().join("bad.jsonl");
    fs::write(
        &bad_path,
        "{\"id\": 0}\n{\"id\": 1}\n{not valid json\n{\"id\": 3}\n",
    )
    .expect("write bad jsonl");
    let bad_idx = JsonlIndex::open(&bad_path).expect("index bad file");
    assert_eq!(bad_idx.get(1).expect("line 2 ok")["id"], json!(1));
    let err = bad_idx.get(2).expect_err("line 3 must error");
    match err {
        DataError::MalformedJsonLine { line, .. } => assert_eq!(line, 3),
        other => panic!("expected MalformedJsonLine at line 3, got {other:?}"),
    }
}

#[test]
fn epoch_sampler_is_deterministic_and_skip_batches_resumes_exact_position() {
    let mut s1 = EpochSampler::new(23, 4, 999, 0, true).expect("s1");
    let mut s2 = EpochSampler::new(23, 4, 999, 0, true).expect("s2");
    assert_eq!(s1.indices(), s2.indices());

    let mut full_batches = Vec::new();
    while let Some(b) = s1.next_batch_indices() {
        full_batches.push(b);
    }
    assert_eq!(full_batches.len(), 6); // 4+4+4+4+4+3

    s2.skip_batches(2);
    let mut resumed_batches = Vec::new();
    while let Some(b) = s2.next_batch_indices() {
        resumed_batches.push(b);
    }
    assert_eq!(resumed_batches, full_batches[2..]);

    // Different epoch with same seed produces a distinct permutation.
    let s_epoch1 = EpochSampler::new(23, 4, 999, 1, true).expect("epoch 1");
    assert_ne!(s_epoch1.indices(), s1.indices());
}

#[test]
fn train_bpe_synthetic_corpus_special_ids_and_vocab_limit() {
    let dir = tempdir().expect("tempdir");
    let corpus_path = dir.path().join("synthetic.jsonl");
    let mut body = String::new();
    for i in 0..200 {
        body.push_str(&format!(
            "{{\"text\": \"synthetic training line {i}: rustral network tokenizer and dataset pipeline\"}}\n"
        ));
    }
    fs::write(&corpus_path, body).expect("write synthetic corpus");

    let specials = vec![
        "<|endoftext|>".to_owned(),
        "<|im_start|>".to_owned(),
        "<|im_end|>".to_owned(),
    ];
    let out_dir = dir.path().join("bpe_out");
    let tok = train_bpe(&[&corpus_path], 300, &specials, &out_dir).expect("train_bpe");

    assert_eq!(tok.token_to_id("<|endoftext|>"), Some(0));
    assert_eq!(tok.token_to_id("<|im_start|>"), Some(1));
    assert_eq!(tok.token_to_id("<|im_end|>"), Some(2));
    assert!(
        tok.vocab_size() <= 300,
        "vocab size {} exceeded 300",
        tok.vocab_size()
    );
}
