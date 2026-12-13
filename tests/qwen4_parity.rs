//! Oracle-anchored Qwen4 greedy parity (numerics-only, no quality claim).
//!
//! The oracle is a pure-C++ llama.cpp binary (mmap, no CPU repack) fed the same
//! token ids; its top-5 at the last prompt position was
//! `[11751, 3750, 1259, 31586, 7201]` for `The capital of France is`.
//!
//! Needs the 30 GB split GGUF, so it is `#[ignore]` by default:
//! `cargo test --release --test qwen4_parity -- --ignored --nocapture`

use std::process::Command;

const MODEL: &str = "data/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf";

fn run_greedy() -> String {
    run_greedy_env(None)
}

/// Same France prompt; `batch` sets `RUSTY_BATCH_PREFILL` (layer-outer with
/// batched dense projections) when given.
fn run_greedy_env(batch: Option<&str>) -> String {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_rusty"));
    cmd.args(["qwen4-greedy", MODEL, "The capital of France is", "1", "40"]);
    if let Some(v) = batch {
        cmd.env("RUSTY_BATCH_PREFILL", v);
    }
    let out = cmd.output().expect("run rusty qwen4-greedy");
    assert!(
        out.status.success(),
        "greedy failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).to_string()
}

/// Top-5 token ids in rank order from the `top5=[id:score ...]` line.
fn top5_ids(stdout: &str) -> Vec<String> {
    let line = stdout
        .lines()
        .find(|l| l.contains("top5=["))
        .unwrap_or_else(|| panic!("no top5 line in {stdout}"));
    // top5=[11751:16.746 3750:16.023 ...] -> ids in rank order
    let inner = line
        .split("top5=[")
        .nth(1)
        .unwrap()
        .split(']')
        .next()
        .unwrap();
    inner
        .split_whitespace()
        .map(|t| t.split(':').next().unwrap().to_string())
        .collect()
}

#[test]
#[ignore = "needs the 30 GB Qwen4 split GGUF; run with --release --ignored"]
fn greedy_top5_matches_llama_cpp_oracle() {
    if !std::path::Path::new(MODEL).exists() {
        eprintln!("skip: {MODEL} not present");
        return;
    }
    let stdout = run_greedy();
    let ids = top5_ids(&stdout);
    // Oracle anchor: llama.cpp qwen4exp, same ids [760,6511,314,9338,369].
    assert_eq!(
        ids,
        ["11751", "3750", "1259", "31586", "7201"],
        "stdout={stdout}"
    );
}

/// Run the France prompt with an optional SSD state dir (`ES-3-c`), returning
/// stdout + stderr so the caller can see the cache hit/store lines.
fn run_greedy_state(dir: Option<&std::path::Path>) -> String {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_rusty"));
    cmd.args(["qwen4-greedy", MODEL, "The capital of France is", "4", "40"]);
    if let Some(d) = dir {
        cmd.env("RUSTY_QWEN4_STATE_DIR", d);
    }
    let out = cmd.output().expect("run rusty qwen4-greedy");
    assert!(
        out.status.success(),
        "greedy failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

/// ES-3-c: a second run restores the post-prefill state from disk and must
/// continue bit-exactly like the first (fresh prefill) run.
#[test]
#[ignore = "needs the 30 GB Qwen4 split GGUF; run with --release --ignored"]
fn state_cache_reuse_matches_fresh_prefill() {
    if !std::path::Path::new(MODEL).exists() {
        eprintln!("skip: {MODEL} not present");
        return;
    }
    let dir = std::path::Path::new("target/live/qwen4_state_test");
    let _ = std::fs::remove_dir_all(dir);
    let first = run_greedy_state(Some(dir));
    assert!(first.contains("state cache: stored"), "first run: {first}");
    let second = run_greedy_state(Some(dir));
    assert!(second.contains("state cache: hit"), "second run: {second}");
    assert!(!second.contains("state cache: stored"));
    let keep = |s: &str| -> Vec<String> {
        s.lines()
            .filter(|l| l.contains("gen pos=") || l.starts_with("FULL="))
            .map(str::to_string)
            .collect()
    };
    assert_eq!(keep(&first), keep(&second), "cached continuation diverged");
}

/// ES-1 acceptance: the batched layer-outer prefill must land on the same
/// final top-5 as the token-outer reference order.
#[test]
#[ignore = "needs the 30 GB Qwen4 split GGUF; run with --release --ignored"]
fn batched_prefill_matches_token_outer_top5() {
    if !std::path::Path::new(MODEL).exists() {
        eprintln!("skip: {MODEL} not present");
        return;
    }
    let reference = top5_ids(&run_greedy());
    let batched = top5_ids(&run_greedy_env(Some("1")));
    assert_eq!(batched, reference, "batched top5 diverged from token-outer");
}

#[test]
#[ignore = "needs the 30 GB Qwen4 split GGUF; run with --release --ignored"]
fn greedy_sequence_matches_llama_cpp_oracle() {
    if !std::path::Path::new(MODEL).exists() {
        eprintln!("skip: {MODEL} not present");
        return;
    }
    let out = Command::new(env!("CARGO_BIN_EXE_rusty"))
        .args(["qwen4-greedy", MODEL, "2+2=", "8", "40"])
        .output()
        .expect("run rusty qwen4-greedy");
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    let gen: Vec<&str> = stdout
        .lines()
        .filter(|l| l.contains("gen pos="))
        .map(|l| {
            l.split("next=")
                .nth(1)
                .unwrap()
                .split_whitespace()
                .next()
                .unwrap()
        })
        .collect();
    // Oracle anchor: llama.cpp greedy continuation of "2+2=" (8 tokens).
    assert_eq!(
        gen,
        ["20", "364", "2663", "314", "220", "17", "321", "220"],
        "stdout={stdout}"
    );
}

/// Layer-input parity against the llama.cpp oracle: both binaries dump the
/// residual stream entering every layer as `[token][layer][n_embd]` f32 LE
/// (`ORACLE_DUMP_LAYER_INP` / `RUSTY_DUMP_LAYER_INP`). Layer 0 is the embedding
/// gather and must match exactly; later layers drift because llama.cpp
/// quantizes activations to q8_1 while the Rusty path stays f32, so the gate is
/// a relative max-error budget per layer.
///
/// The oracle binary is machine-local scratch (`S:/rust/GSV/target/live/oracle.exe`,
/// rebuild via `build_oracle.sh`); override with `QWEN4_ORACLE_BIN`. It needs the
/// MSYS2 UCRT64 runtime DLLs on PATH.
#[test]
#[ignore = "needs the 30 GB Qwen4 split GGUF + oracle binary; run with --release --ignored"]
fn layer_inputs_match_llama_cpp_oracle() {
    if !std::path::Path::new(MODEL).exists() {
        eprintln!("skip: {MODEL} not present");
        return;
    }
    let oracle_bin = std::env::var("QWEN4_ORACLE_BIN")
        .unwrap_or_else(|_| "S:/rust/GSV/target/live/oracle.exe".to_string());
    if !std::path::Path::new(&oracle_bin).exists() {
        eprintln!("skip: oracle binary {oracle_bin} not present (set QWEN4_ORACLE_BIN)");
        return;
    }
    const N_LAYERS: usize = 40;
    const N_EMBD: usize = 2048;
    let dir = std::path::Path::new("target/live/qwen4_parity");
    std::fs::create_dir_all(dir).expect("create dump dir");
    let oracle_dump = dir.join("oracle_layer_inp.bin");
    let rusty_dump = dir.join("rusty_layer_inp.bin");
    let _ = std::fs::remove_file(&oracle_dump);
    let _ = std::fs::remove_file(&rusty_dump);

    let oracle = Command::new(&oracle_bin)
        .args([MODEL, "The capital of France is"])
        .env("ORACLE_DUMP_LAYER_INP", &oracle_dump)
        .env("ORACLE_THREADS", "6")
        .output()
        .expect("run oracle");
    assert!(
        oracle.status.success(),
        "oracle failed: {}",
        String::from_utf8_lossy(&oracle.stderr)
    );

    let rusty = Command::new(env!("CARGO_BIN_EXE_rusty"))
        .args(["qwen4-greedy", MODEL, "The capital of France is", "1", "40"])
        .env("RUSTY_DUMP_LAYER_INP", &rusty_dump)
        .output()
        .expect("run rusty qwen4-greedy");
    assert!(
        rusty.status.success(),
        "rusty failed: {}",
        String::from_utf8_lossy(&rusty.stderr)
    );

    let read_f32 = |path: &std::path::Path| -> Vec<f32> {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        assert_eq!(bytes.len() % 4, 0);
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    };
    let oracle = read_f32(&oracle_dump);
    let rusty = read_f32(&rusty_dump);
    assert_eq!(
        oracle.len(),
        rusty.len(),
        "dump size mismatch: oracle {} vs rusty {} floats (tokenizer or layer-count drift)",
        oracle.len(),
        rusty.len()
    );
    let floats_per_token = N_LAYERS * N_EMBD;
    assert_eq!(oracle.len() % floats_per_token, 0);
    let n_tokens = oracle.len() / floats_per_token;
    assert_eq!(
        n_tokens, 5,
        "expected 5 prompt tokens for the France prompt"
    );

    let mut worst = 0.0f64;
    for il in 0..N_LAYERS {
        let mut maxd = 0.0f64;
        let mut maxa = 0.0f64;
        let mut sum2 = 0.0f64;
        for t in 0..n_tokens {
            for i in 0..N_EMBD {
                let idx = (t * N_LAYERS + il) * N_EMBD + i;
                let d = oracle[idx] as f64 - rusty[idx] as f64;
                maxd = maxd.max(d.abs());
                maxa = maxa.max((oracle[idx] as f64).abs());
                sum2 += d * d;
            }
        }
        let rms = (sum2 / (n_tokens * N_EMBD) as f64).sqrt();
        let rel = if maxa > 0.0 { maxd / maxa } else { 0.0 };
        eprintln!("layer {il:2} max_abs={maxd:.5} rms={rms:.5} oracle_max={maxa:.4} rel={rel:.5}");
        if il == 0 {
            // embedding is a pure gather: must be bit-identical
            assert!(maxd < 1e-6, "layer 0 embedding mismatch max_abs={maxd}");
        }
        assert!(
            rel < 0.05,
            "layer {il} relative max error {rel:.5} exceeds the 5% q8_1-drift budget"
        );
        worst = worst.max(rel);
    }
    eprintln!("worst relative layer-input error: {worst:.5}");
}
