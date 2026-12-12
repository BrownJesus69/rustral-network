//! Integration tests for `PretrainDataset`, `SftDataset`, and epoch loaders.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use candle_core::DType;
use serde_json::json;
use tempfile::tempdir;

use rustral_data::{
    EpochSampler, PretrainDataset, PretrainLoader, SftConfig, SftDataset, SftLoader, IGNORE_INDEX,
};
use rustral_tokenizer::RustralTokenizer;

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("fixtures")
}

fn load_tokenizer() -> Arc<RustralTokenizer> {
    Arc::new(RustralTokenizer::from_dir(fixtures_dir()).expect("load fixture tokenizer"))
}

/// Independently locates every assistant supervision span in `tokens`
/// (strictly after `bos_pat` up to and including `eos_pat`).
fn independent_assistant_mask(tokens: &[i64], bos_pat: &[i64], eos_pat: &[i64]) -> Vec<bool> {
    let mut mask = vec![false; tokens.len()];
    let mut cursor = 0;
    while cursor + bos_pat.len() <= tokens.len() {
        if &tokens[cursor..cursor + bos_pat.len()] == bos_pat {
            let reply_start = cursor + bos_pat.len();
            let mut pos = reply_start;
            let mut found_end = tokens.len();
            while pos + eos_pat.len() <= tokens.len() {
                if &tokens[pos..pos + eos_pat.len()] == eos_pat {
                    found_end = pos + eos_pat.len();
                    break;
                }
                pos += 1;
            }
            for flag in &mut mask[reply_start..found_end] {
                *flag = true;
            }
            cursor = found_end;
        } else {
            cursor += 1;
        }
    }
    mask
}

#[test]
fn sft_multi_turn_labels_match_assistant_spans_token_by_token() {
    let tok = load_tokenizer();
    let dir = tempdir().expect("tempdir");
    let jsonl = dir.path().join("sft_multi.jsonl");

    let record = json!({
        "conversations": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "1+1?"},
            {"role": "assistant", "content": "2"},
            {"role": "user", "content": "Capital of France?"},
            {"role": "assistant", "content": "Paris", "reasoning_content": "France capital is Paris."}
        ]
    });
    fs::write(&jsonl, format!("{record}\n")).expect("write sft jsonl");

    let mut cfg = SftConfig::new(256);
    cfg.add_system_ratio = 0.0;
    cfg.remove_empty_think = Some(false);
    let ds = SftDataset::new(&jsonl, Arc::clone(&tok), cfg).expect("open sft dataset");

    let sample = ds
        .get(0)
        .expect("get sample")
        .expect("sample must be emitted");
    assert_eq!(sample.input_ids.len(), 256);
    assert_eq!(sample.labels.len(), 256);

    let bos_pat: Vec<i64> = tok
        .encode("<|im_start|>assistant\n", false)
        .expect("encode bos_pat")
        .into_iter()
        .map(i64::from)
        .collect();
    let eos_pat: Vec<i64> = tok
        .encode("<|im_end|>\n", false)
        .expect("encode eos_pat")
        .into_iter()
        .map(i64::from)
        .collect();

    let pad = i64::from(tok.pad_id());
    let active_len = sample
        .input_ids
        .iter()
        .rposition(|&id| id != pad)
        .map_or(0, |idx| idx + 1);
    let expected_mask =
        independent_assistant_mask(&sample.input_ids[..active_len], &bos_pat, &eos_pat);

    let mut supervised_count = 0usize;
    for (pos, (&input_id, &label)) in sample
        .input_ids
        .iter()
        .zip(sample.labels.iter())
        .enumerate()
    {
        let should_supervise = expected_mask.get(pos).copied().unwrap_or(false);
        if should_supervise {
            assert_eq!(label, input_id, "expected supervised token at pos {pos}");
            supervised_count += 1;
        } else {
            assert_eq!(label, IGNORE_INDEX, "expected IGNORE_INDEX at pos {pos}");
        }
    }
    assert!(supervised_count > 0);
    let eos_hits: usize = (0..active_len.saturating_sub(eos_pat.len() - 1))
        .filter(|&p| {
            sample.input_ids[p..p + eos_pat.len()] == eos_pat[..]
                && sample.labels[p..p + eos_pat.len()] == eos_pat[..]
        })
        .count();
    assert_eq!(
        eos_hits, 2,
        "both assistant turns must supervise <|im_end|>\\n"
    );
}

#[test]
fn sft_drops_no_supervision_samples_and_never_emits_all_ignore_rows() {
    let tok = load_tokenizer();
    let dir = tempdir().expect("tempdir");
    let jsonl = dir.path().join("sft_drop.jsonl");

    let long_user = "explain quantum mechanics in complete detail ".repeat(20);
    let dropped_rec = json!({
        "conversations": [
            {"role": "system", "content": "You are a very detailed physics professor."},
            {"role": "user", "content": long_user},
            {"role": "assistant", "content": "Short answer."}
        ]
    });
    let kept_rec = json!({
        "conversations": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"}
        ]
    });
    fs::write(&jsonl, format!("{dropped_rec}\n{kept_rec}\n")).expect("write sft jsonl");

    let mut cfg = SftConfig::new(32);
    cfg.add_system_ratio = 0.0;
    cfg.remove_empty_think = Some(true);
    let ds = SftDataset::new(&jsonl, Arc::clone(&tok), cfg).expect("open sft dataset");

    let sampler = EpochSampler::new(ds.len(), 2, 123, 0, false).expect("sampler");
    let batches: Vec<_> = SftLoader::new(&ds, sampler, false)
        .collect::<Result<Vec<_>, _>>()
        .expect("iterate sft loader");

    let stats = ds.stats().expect("stats");
    assert_eq!(stats.total_seen, 2);
    assert_eq!(stats.dropped_no_supervision, 1);
    assert_eq!(stats.emitted, 1);
    assert_eq!(batches.len(), 1);

    for batch in &batches {
        assert_eq!(batch.input_ids.dtype(), DType::I64);
        assert_eq!(batch.labels.dtype(), DType::I64);
        let rows = batch.labels.to_vec2::<i64>().expect("labels to_vec2");
        for row in rows {
            assert!(
                row.iter().any(|&v| v != IGNORE_INDEX),
                "emitted batch row must not have all labels == -100"
            );
        }
    }
}

#[test]
fn sft_keeps_partially_truncated_reply_and_counts_truncated() {
    let tok = load_tokenizer();
    let dir = tempdir().expect("tempdir");
    let jsonl = dir.path().join("sft_trunc.jsonl");

    let long_reply = "Rust provides memory safety without garbage collection. ".repeat(12);
    let rec = json!({
        "conversations": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": long_reply}
        ]
    });
    fs::write(&jsonl, format!("{rec}\n")).expect("write jsonl");

    let mut cfg = SftConfig::new(32);
    cfg.add_system_ratio = 0.0;
    cfg.remove_empty_think = Some(true);
    let ds = SftDataset::new(&jsonl, Arc::clone(&tok), cfg).expect("open sft dataset");

    let sample = ds
        .get(0)
        .expect("get sample")
        .expect("truncated sample must be kept");
    assert_eq!(sample.input_ids.len(), 32);
    assert_eq!(sample.labels.len(), 32);

    let supervised: Vec<i64> = sample
        .labels
        .iter()
        .copied()
        .filter(|&l| l != IGNORE_INDEX)
        .collect();
    assert!(
        !supervised.is_empty(),
        "kept sample must have non-empty label prefix"
    );

    let stats = ds.stats().expect("stats");
    assert_eq!(stats.total_seen, 1);
    assert_eq!(stats.emitted, 1);
    assert_eq!(stats.truncated, 1);
    assert_eq!(stats.dropped_no_supervision, 0);
}

#[test]
fn pretrain_sample_layout_and_padding_mask() {
    let tok = load_tokenizer();
    let dir = tempdir().expect("tempdir");
    let jsonl = dir.path().join("pretrain.jsonl");

    let text = "Hello, world!";
    fs::write(
        &jsonl,
        format!(
            "{}\n{}\n",
            json!({"text": text}),
            json!({"text": "Second line."})
        ),
    )
    .expect("write pretrain jsonl");

    let max_len = 16;
    let ds = PretrainDataset::new(&jsonl, Arc::clone(&tok), max_len).expect("open pretrain");
    let sample = ds.get(0).expect("get pretrain sample");

    let body = tok.encode(text, false).expect("encode text");
    assert!(body.len() + 2 < max_len);

    assert_eq!(sample.input_ids.len(), max_len);
    assert_eq!(sample.input_ids[0], i64::from(tok.bos_id()));
    for (idx, &tid) in body.iter().enumerate() {
        assert_eq!(sample.input_ids[1 + idx], i64::from(tid));
    }
    let eos_pos = 1 + body.len();
    assert_eq!(sample.input_ids[eos_pos], i64::from(tok.eos_id()));
    for &pad in &sample.input_ids[eos_pos + 1..] {
        assert_eq!(pad, i64::from(tok.pad_id()));
    }

    for pos in 0..=eos_pos {
        assert_eq!(sample.labels[pos], sample.input_ids[pos]);
    }
    for &lbl in &sample.labels[eos_pos + 1..] {
        assert_eq!(lbl, IGNORE_INDEX);
    }

    let sampler = EpochSampler::new(ds.len(), 2, 7, 0, false).expect("sampler");
    let mut loader = PretrainLoader::new(&ds, sampler, false);
    let batch = loader.next().expect("one batch").expect("batch ok");
    assert_eq!(batch.dims().expect("dims"), (2, max_len));
    assert_eq!(batch.input_ids.dtype(), DType::I64);
    assert_eq!(batch.labels.dtype(), DType::I64);
}

#[test]
fn sft_handles_json_string_tools_and_tool_calls_deterministically() {
    let tok = load_tokenizer();
    let dir = tempdir().expect("tempdir");
    let jsonl = dir.path().join("sft_tools.jsonl");

    let tools_str = json!([{
        "type": "function",
        "function": {
            "name": "ping",
            "description": "Ping host",
            "parameters": {"type": "object", "properties": {}}
        }
    }])
    .to_string();
    let calls_str = json!([{
        "function": {"name": "ping", "arguments": {}}
    }])
    .to_string();

    let rec = json!({
        "conversations": [
            {"role": "system", "content": "Use tools.", "tools": tools_str},
            {"role": "user", "content": "Ping now"},
            {"role": "assistant", "content": "", "tool_calls": calls_str},
            {"role": "tool", "content": "{\"ok\": true}"},
            {"role": "assistant", "content": "Done."}
        ]
    });
    fs::write(&jsonl, format!("{rec}\n")).expect("write sft tools jsonl");

    let mut cfg = SftConfig::new(512);
    cfg.seed = 77;
    let ds1 = SftDataset::new(&jsonl, Arc::clone(&tok), cfg.clone()).expect("ds1");
    let ds2 = SftDataset::new(&jsonl, Arc::clone(&tok), cfg).expect("ds2");

    let s1 = ds1.get(0).expect("s1 ok").expect("s1 emitted");
    let s2 = ds2.get(0).expect("s2 ok").expect("s2 emitted");
    assert_eq!(s1, s2, "same seed must produce identical SFT sample");
    assert!(s1.labels.iter().any(|&l| l != IGNORE_INDEX));
}
