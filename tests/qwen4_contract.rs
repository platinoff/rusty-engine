use rusty_engine::gguf::parse_file;
use std::path::PathBuf;

fn qwen4_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data/models")
}

#[test]
#[ignore = "local evidence: reads Qwen4 GGUF from data/models"]
fn qwen4_tensor_contract_blk0() {
    let dir = qwen4_dir();
    let shard2 = dir.join("Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf");
    let shard3 = dir.join("Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf");
    assert!(shard2.exists(), "missing {}", shard2.display());
    assert!(shard3.exists(), "missing {}", shard3.display());
    let f2 = parse_file(&shard2, 64 * 1024).expect("parse shard2");
    let f3 = parse_file(&shard3, 64 * 1024).expect("parse shard3");
    let tensors: Vec<_> = f2.tensors.iter().chain(f3.tensors.iter()).collect();
    let must: &[(&str, &[usize])] = &[
        ("token_embd.weight", &[2048, 248320]),
        ("output.weight", &[2048, 248320]),
        ("output_hc_norm.weight", &[8192]),
        ("output_hc_down.weight", &[8192, 256]),
        ("output_hc_up.weight", &[256, 8192]),
        ("per_layer_token_embd.weight", &[128, 160003584]),
        ("blk.0.attn_qkv_gate.weight", &[2048, 12288]),
        ("blk.0.ssm_out.weight", &[4096, 2048]),
        ("blk.0.ssm_norm.weight", &[128]),
        ("blk.0.ssm_a", &[32]),
        ("blk.0.ssm_dt.bias", &[32]),
        ("blk.0.ssm_conv1d.weight", &[4, 8192]),
        ("blk.0.ssm_beta_alpha.weight", &[2048, 64]),
        ("blk.0.ffn_gate_inp.weight", &[2048, 256]),
        ("blk.0.ffn_gate_exps.weight", &[2048, 512, 256]),
        ("blk.0.ffn_up_exps.weight", &[2048, 512, 256]),
        ("blk.0.ffn_down_exps.weight", &[512, 2048, 256]),
        ("blk.0.ffn_gate_shexp.weight", &[2048, 512]),
        ("blk.0.ffn_up_shexp.weight", &[2048, 512]),
        ("blk.0.ffn_down_shexp.weight", &[512, 2048]),
        ("blk.0.ffn_gate_inp_shexp.weight", &[2048]),
        ("blk.0.hc_attn_norm.weight", &[8192]),
        ("blk.0.hc_ffn_norm.weight", &[8192]),
        ("blk.0.hc_attn_up.weight", &[256, 8192]),
        ("blk.0.hc_ffn_up.weight", &[256, 8192]),
        ("blk.0.hc_attn_down_inject.weight", &[8192, 260]),
        ("blk.0.hc_ffn_down_inject.weight", &[8192, 260]),
    ];
    for (name, dims) in must {
        let t = tensors
            .iter()
            .find(|t| t.name == *name)
            .unwrap_or_else(|| panic!("missing tensor {name}"));
        assert_eq!(t.dims.as_slice(), *dims, "dims mismatch for {name}");
    }
}

#[test]
#[ignore = "local evidence: reads Qwen4 GGUF from data/models"]
fn qwen4_shexp_q8_dequant_smoke() {
    use rusty_engine::gguf::read_tensor_bytes;
    use rusty_engine::quant::dequant;
    let dir = qwen4_dir();
    let shard3 = dir.join("Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf");
    let file = parse_file(&shard3, 64 * 1024).expect("parse shard3");
    let bytes =
        read_tensor_bytes(&shard3, &file, "blk.0.ffn_gate_shexp.weight").expect("read tensor");
    let vals = dequant(8, &bytes).expect("dequant q8_0");
    assert_eq!(vals.len(), 2048 * 512);
    assert!(vals.iter().all(|v| v.is_finite()));
    // Regression anchor (rusty-engine dequant_q8_0, blk.0 gate_shexp).
    let sum: f64 = vals.iter().map(|v| *v as f64).sum();
    assert!((sum - 17.107444286346436).abs() < 1e-6, "sum drift: {sum}");
    assert!((vals[0] as f64 - (-0.009920597)).abs() < 1e-6);
    assert!((vals[1] as f64 - 0.035052776).abs() < 1e-6);
    assert!((vals[100] as f64 - 0.029436111).abs() < 1e-6);
    assert!((vals[vals.len() - 1] as f64 - (-0.028060913)).abs() < 1e-6);
}

#[test]
#[ignore = "local evidence: reads Qwen4 GGUF from data/models"]
fn qwen4_routed_expert_q4k_dequant_smoke() {
    use rusty_engine::gguf::read_tensor_bytes;
    use rusty_engine::quant::dequant;
    let dir = qwen4_dir();
    let shard2 = dir.join("Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf");
    let file = parse_file(&shard2, 64 * 1024).expect("parse shard2");
    let bytes =
        read_tensor_bytes(&shard2, &file, "blk.0.ffn_gate_exps.weight").expect("read tensor");
    // One expert: [2048,512] Q4_K = 1048576 values = 589824 bytes.
    let one = &bytes[..589_824];
    let vals = dequant(12, one).expect("dequant q4_k");
    assert_eq!(vals.len(), 2048 * 512);
    assert!(vals.iter().all(|v| v.is_finite()));
    // Regression anchor (rusty-engine dequant_q4_k, blk.0 gate_exps expert 0).
    let sum: f64 = vals.iter().map(|v| *v as f64).sum();
    assert!(
        (sum - (-79.88164007663727)).abs() < 1e-6,
        "sum drift: {sum}"
    );
    assert!((vals[0] as f64 - 0.021850348).abs() < 1e-6);
    assert!((vals[1] as f64 - (-0.04829371)).abs() < 1e-6);
    assert!((vals[100] as f64 - (-0.00037670135)).abs() < 1e-6);
    assert!((vals[vals.len() - 1] as f64 - (-0.0076169968)).abs() < 1e-6);
}
