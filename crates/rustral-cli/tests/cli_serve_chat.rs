//! End-to-end CLI integration tests for pretrain -> `rustral chat --prompt` and `rustral serve`.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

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

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn pick_ephemeral_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().port()
}

fn http_request(
    port: u16,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> std::io::Result<(u16, String)> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;

    let payload = body.unwrap_or("");
    let req = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n")
    };
    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let mut response = String::new();
    stream.read_to_string(&mut response)?;
    let (headers, resp_body) = response.split_once("\r\n\r\n").ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, "malformed HTTP response")
    })?;
    let status = headers
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "missing status code")
        })?;
    Ok((status, resp_body.to_owned()))
}

#[test]
fn cli_pretrain_5_steps_then_chat_prompt_and_serve_health_and_completion() {
    let tmp = TempDir::new().unwrap();
    let work = tmp.path();
    let tok_dir = fixtures_dir();

    // 1. Write synthetic pretrain corpus and train a tiny model for 5 steps.
    let pretrain_jsonl = work.join("pretrain.jsonl");
    let mut f = File::create(&pretrain_jsonl).unwrap();
    for i in 0..80 {
        writeln!(
            f,
            r#"{{"text": "Hello from Rustral Network sample {i}. The quick brown fox jumps over the lazy dog."}}"#
        )
        .unwrap();
    }

    let train_out = Command::new(rustral_bin())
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
            "64",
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
            "5",
            "--device",
            "cpu",
            "--dtype",
            "f32",
        ])
        .output()
        .unwrap();
    assert!(
        train_out.status.success(),
        "pretrain failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&train_out.stdout),
        String::from_utf8_lossy(&train_out.stderr)
    );

    let weights = work.join("out").join("pretrain_32.safetensors");
    let resume_state_path = work
        .join("checkpoints")
        .join("pretrain_32_resume")
        .join("state.json");
    assert!(weights.is_file());
    assert!(resume_state_path.is_file());

    // Extract plain `config.json` from `state.json["model_config"]` for `rustral serve`.
    let state_json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&resume_state_path).unwrap()).unwrap();
    let config_path = work.join("config.json");
    fs::write(
        &config_path,
        serde_json::to_string_pretty(&state_json["model_config"]).unwrap(),
    )
    .unwrap();

    // 2. `rustral chat --prompt` produces output and exits 0.
    let chat_out = Command::new(rustral_bin())
        .args([
            "--log-level",
            "error",
            "chat",
            "--weights",
            weights.to_str().unwrap(),
            "--config",
            config_path.to_str().unwrap(),
            "--tokenizer",
            tok_dir.to_str().unwrap(),
            "--device",
            "cpu",
            "--temperature",
            "0.8",
            "--top-p",
            "0.95",
            "--top-k",
            "50",
            "--max-new-tokens",
            "12",
            "--seed",
            "42",
            "--prompt",
            "Hello",
        ])
        .output()
        .unwrap();
    assert!(
        chat_out.status.success(),
        "chat --prompt failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&chat_out.stdout),
        String::from_utf8_lossy(&chat_out.stderr)
    );
    let chat_stdout = String::from_utf8_lossy(&chat_out.stdout);
    assert!(
        !chat_stdout.trim().is_empty(),
        "expected non-empty output from `rustral chat --prompt`"
    );

    // 3. Interactive `rustral chat` handles `/reset` and `/exit` cleanly over stdin.
    let mut interactive = Command::new(rustral_bin())
        .args([
            "--log-level",
            "error",
            "chat",
            "--weights",
            weights.to_str().unwrap(),
            "--tokenizer",
            tok_dir.to_str().unwrap(),
            "--device",
            "cpu",
            "--max-new-tokens",
            "4",
            "--temperature",
            "0.0",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = interactive.stdin.as_mut().unwrap();
        writeln!(stdin, "hi").unwrap();
        writeln!(stdin, "/reset").unwrap();
        writeln!(stdin, "/exit").unwrap();
    }
    let inter_out = interactive.wait_with_output().unwrap();
    assert!(
        inter_out.status.success(),
        "interactive chat failed:\nstderr: {}",
        String::from_utf8_lossy(&inter_out.stderr)
    );
    assert!(String::from_utf8_lossy(&inter_out.stdout).contains("[history cleared]"));

    // 4. `rustral serve` on an ephemeral port answers GET /health and POST /v1/chat/completions.
    let port = pick_ephemeral_port();
    let child = Command::new(rustral_bin())
        .args([
            "--log-level",
            "warn",
            "serve",
            "--weights",
            weights.to_str().unwrap(),
            "--config",
            config_path.to_str().unwrap(),
            "--tokenizer",
            tok_dir.to_str().unwrap(),
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--max-queue",
            "4",
            "--device",
            "cpu",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let _guard = ChildGuard(child);

    let deadline = Instant::now() + Duration::from_secs(15);
    let health_body = loop {
        match http_request(port, "GET", "/health", None) {
            Ok((200, body)) => break body,
            _ if Instant::now() < deadline => thread::sleep(Duration::from_millis(50)),
            Err(err) => panic!("server never became healthy on port {port}: {err}"),
            Ok((code, body)) => panic!("unexpected /health status {code}: {body}"),
        }
    };
    let health_json: serde_json::Value = serde_json::from_str(&health_body).unwrap();
    assert_eq!(health_json["status"].as_str(), Some("ok"));

    let req_body = serde_json::json!({
        "model": "pretrain_32",
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": false,
        "max_tokens": 8,
        "temperature": 0.0
    })
    .to_string();
    let (status, comp_body) =
        http_request(port, "POST", "/v1/chat/completions", Some(&req_body)).unwrap();
    assert_eq!(status, 200, "unexpected completion response: {comp_body}");
    let comp_json: serde_json::Value = serde_json::from_str(&comp_body).unwrap();
    assert_eq!(comp_json["object"].as_str(), Some("chat.completion"));
    assert_eq!(
        comp_json["choices"][0]["message"]["role"].as_str(),
        Some("assistant")
    );
    assert!(comp_json["usage"]["prompt_tokens"].as_u64().unwrap() > 0);
}
