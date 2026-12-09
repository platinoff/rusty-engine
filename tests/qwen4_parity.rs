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
    let out = Command::new(env!("CARGO_BIN_EXE_rusty"))
        .args(["qwen4-greedy", MODEL, "The capital of France is", "1", "40"])
        .output()
        .expect("run rusty qwen4-greedy");
    assert!(
        out.status.success(),
        "greedy failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).to_string()
}

#[test]
#[ignore = "needs the 30 GB Qwen4 split GGUF; run with --release --ignored"]
fn greedy_top5_matches_llama_cpp_oracle() {
    if !std::path::Path::new(MODEL).exists() {
        eprintln!("skip: {MODEL} not present");
        return;
    }
    let stdout = run_greedy();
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
    let ids: Vec<&str> = inner
        .split_whitespace()
        .map(|t| t.split(':').next().unwrap())
        .collect();
    // Oracle anchor: llama.cpp qwen4exp, same ids [760,6511,314,9338,369].
    assert_eq!(
        ids,
        ["11751", "3750", "1259", "31586", "7201"],
        "line={line}"
    );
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
