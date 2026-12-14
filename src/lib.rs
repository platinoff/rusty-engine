//! `rusty_engine` — pure-Rust Mixture-of-Experts inference engine (GGUF-first).
//!
//! The differentiator vs [`llama-rs`](https://github.com/platinoff) is that the
//! MoE router, per-expert FFN and quantized kernels live in **Rust**, not in a
//! C++ backend. GGUF is the first model container so the same crate cross-builds
//! to `exe` (Windows), `bin` (Linux amd64/arm64) and `apk` (Android arm64).
//!
//! Module map (see `docs/ARCHITECTURE.md`):
//! - [`eval`]  — model-free perplexity/log-softmax smoke primitives (`PH-405c`)
//! - [`core`]  — dtypes, tensor descriptors, error/result types
//! - [`gguf`]  — GGUF v3 header + tensor-info parsing (B1)
//! - [`loader`] — mmap + staged disk→RAM loaders with progress (PH-103, first non-std dep)
//! - [`moe`]   — top-k router + expert FFN (the differentiator, B4)
//! - [`moe_expert_loader`] — A1: `(layer, expert, role)` → GGUF/pack byte range
//!   + Q4_K/Q6_K dequant into `ExpertWeights` (pure half of `PH-406`, no node)
//! - [`q35moe_topology`] — A2: residual/RMSNorm + dense/full/GDN attention
//!   state + routed/shared FFN composition (pure prep for `PH-1206`)
//! - [`vit`] — PH-1202: patch-embed, LayerNorm, GELU MLP, non-causal ViT
//!   attention + 2D position interpolation (structural gate, no golden yet)
//! - [`image_input`] — PH-1205: std-only P6 PPM / BMP decode to RGB f32 prefix
//!   bytes for the multimodal chat wire (no trained alignment)
//! - [`vit_real`] — PH-1202: real BF16(30) mmproj tensors → structural ViT
//!   blocks (shape/canary only, no golden or image→answer claim)
//! - [`cache`] — byte-budgeted LRU expert cache + prefetch (B4 `PH-404`)
//! - [`quant`] — block sizes + scalar dequant oracle (B1/B2)
//! - [`patch`] — WSP apply lane: block-bitmap patch-at-dequant (ECO-9.2, 9.3b)
//! - [`kernel`] — fused scalar dot/gemv oracle for Q4_0/Q8_0/K-quants (B2 `PH-201/204`)
//! - [`repack`] — compute-friendly Q4_0/Q8_0 layout, exact vs kernel (B2 `PH-202`)
//! - [`infer`] — transformer forward, paged KV-cache, sampler (B3)
//! - [`forward`] — single-block transformer composition (PH-305d) + seq prefill (PH-305)
//! - [`model`] — GGUF model-config + tensor-geometry validation (PH-305c/e)
//! - [`qmat`]  — quantized/f32 weight matrix with fused matvec (B2 in the forward path)
//! - [`runner`] — dense end-to-end generation on a real GGUF (PH-305)
//! - [`tokenizer`] — GGUF tokenizer metadata + byte-level BPE (fallback + specials)
//! - [`gpt2`] — HF GPT-2/Qwen2 pre-tokenizer regex splitter (std-only, PH-305b)
//! - [`textgen`] — text in / text out pipeline: BPE encode → generate → decode (PH-306b)
//! - [`serve`] — OpenAI-compat HTTP server (B5)
//! - [`slot`] — multi-slot conversation table + prompt cache (B5 `PH-503`)
//! - [`http`] — std-only request→response layer, pure `route()` (B5 `PH-501a`)
//! - [`node`]  — slave/worker runtime over local Wi-Fi (B7/B8)
//! - [`hub`]   — GSV-native master supervisor (Rust k8s-lite, B8)
//! - [`worker`] — hub-edge worker/APK role (register/heartbeat/poll/complete, 2026-10-16)
//! - [`backend`] — compile-time SIMD backend selection (sse/avx/neon, B6 `PH-606`)
//! - [`profile`] — opt-in per-stage wall-clock accounting of the hot forward path
//!   (`RUSTY_PROFILE=1`)

pub mod backend;
pub mod battery;
pub mod cache;
pub mod chatml;
pub mod core;
pub mod eval;
pub mod forward;
pub mod gdn;
pub mod gguf;
pub mod gpt2;
pub mod http;
pub mod hub;
pub mod image_input;
pub mod infer;
pub mod kernel;
pub mod loader;
pub mod log;
pub mod lora;
pub mod model;
pub mod moe;
pub mod moe_expert_loader;
pub mod node;
pub mod patch;
pub mod pool;
pub mod profile;
pub mod q35;
pub mod q35moe_topology;
pub mod qmat;
pub mod quant;
pub mod qwen4_pack;
pub mod qwen4_state;
pub mod qwen4exp;
pub mod qwen4exp_contract;
pub mod repack;
pub mod runner;
pub mod runner35;
pub mod serve;
pub mod slot;
pub mod statecache;
pub mod steering;
pub mod textgen;
pub mod tokenizer;
pub mod vit;
pub mod vit_real;
pub mod worker;
pub mod wsp_bench;

/// `nanojev` — Rust-native port of the open NanoJev decision model (see `src/nanojev/mod.rs`).
pub mod nanojev;

pub use nanojev::model::{nanojev_predict, nanojev_predict_with_limit, NativeRequest};

/// Crate name as reported by `rusty --version` / `banner()`.
pub const CRATE_NAME: &str = "rusty-engine";

/// Semantic version pulled from `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// One-line identity banner.
pub fn banner() -> String {
    format!("{CRATE_NAME} {VERSION} — pure-Rust MoE engine (GGUF-first)")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_matches_cargo_pkg() {
        assert_eq!(VERSION, env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn banner_includes_crate_name() {
        assert!(banner().contains(CRATE_NAME));
    }
}
