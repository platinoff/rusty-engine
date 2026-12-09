use rusty_engine::gguf::parse_file;
use std::path::PathBuf;

/// Qwen4 expert parity anchor: (layer, expert, label, sum, o0, o1, o100, o1024, o2047).
type Qwen4Anchor<'a> = (usize, usize, &'a str, f64, f64, f64, f64, f64, f64);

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

fn deterministic_hidden(seed: u64, token: usize) -> Vec<f64> {
    (0..2048)
        .map(|i| {
            let h = (i as u64 + 1)
                .wrapping_mul(6364136223846793005)
                .wrapping_add((token as u64 + 1).wrapping_mul(1442695040888963407))
                .wrapping_add(seed.wrapping_mul(2862933555777941757));
            let u = (h >> 33) as f64 / u32::MAX as f64;
            u * 2.0 - 1.0
        })
        .collect()
}

fn matvec(rows: usize, cols: usize, w: &[f32], x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; rows];
    for r in 0..rows {
        let mut s = 0.0f64;
        let row = &w[r * cols..(r + 1) * cols];
        for c in 0..cols {
            s += (row[c] as f64) * x[c];
        }
        out[r] = s;
    }
    out
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

#[test]
#[ignore = "local evidence: reads Qwen4 expert pack from L:/gsv_mirror"]
fn qwen4_l0_e208_ffn_parity_anchor() {
    use rusty_engine::quant::dequant;
    use std::io::{Read, Seek, SeekFrom};
    let pack = std::path::PathBuf::from(
        "L:/gsv_mirror/models/gsv-qwen4-35b-a3b/expert-pack/experts-L00.pack",
    );
    if !pack.exists() {
        eprintln!("skip: missing {}", pack.display());
        return;
    }
    let rec = 589824u64 * 3;
    let off = 208u64 * rec;
    let mut f = std::fs::File::open(&pack).expect("open pack");
    f.seek(SeekFrom::Start(off)).unwrap();
    let mut gate_b = vec![0u8; 589824];
    let mut up_b = vec![0u8; 589824];
    let mut down_b = vec![0u8; 589824];
    f.read_exact(&mut gate_b).unwrap();
    f.read_exact(&mut up_b).unwrap();
    f.read_exact(&mut down_b).unwrap();
    let gate = dequant(12, &gate_b).expect("dq gate");
    let up = dequant(12, &up_b).expect("dq up");
    let down = dequant(12, &down_b).expect("dq down");
    let x = deterministic_hidden(7, 0);
    // GSV reference orientation: gate/up [512 rows x 2048 cols], down [2048 rows x 512 cols]
    let g = matvec(512, 2048, &gate, &x);
    let u = matvec(512, 2048, &up, &x);
    let act: Vec<f64> = g
        .iter()
        .zip(u.iter())
        .map(|(gv, uv)| silu(*gv) * *uv)
        .collect();
    let out = matvec(2048, 512, &down, &act);
    assert_eq!(out.len(), 2048);
    assert!(out.iter().all(|v| v.is_finite()));
    let sum: f64 = out.iter().sum();
    // Anchor from GSV routed_expert_real_reference (QWEN4_VERSUS_L0_E208_FFN_ANCHOR_2026-12-07.json)
    let tol = 1e-4;
    assert!((sum - 4.612756886571).abs() < tol, "sum {sum}");
    assert!((out[0] - (-0.1103047628014)).abs() < tol, "out0 {}", out[0]);
    assert!((out[1] - 0.2879621582031).abs() < tol, "out1 {}", out[1]);
    assert!(
        (out[100] - (-0.2993801310678)).abs() < tol,
        "out100 {}",
        out[100]
    );
    assert!(
        (out[1024] - (-0.08160162011058)).abs() < tol,
        "out1024 {}",
        out[1024]
    );
    assert!(
        (out[2047] - (-0.01483143008763)).abs() < tol,
        "out2047 {}",
        out[2047]
    );
}

#[test]
#[ignore = "local evidence: reads Qwen4 expert pack from L:/gsv_mirror"]
fn qwen4_ffn_parity_anchors_l1_l2_l39() {
    use rusty_engine::quant::dequant;
    use std::io::{Read, Seek, SeekFrom};
    let cases: &[Qwen4Anchor] = &[
        (
            1,
            9,
            "L01",
            -11.06009565795,
            -0.3250022323687,
            0.1679619094651,
            0.2079068042850,
            -0.3090628117201,
            -0.03798364285510,
        ),
        (
            2,
            253,
            "L02",
            -1.678047428291,
            -0.2014818347655,
            0.2262845713529,
            -0.09074041487049,
            -0.01587508136797,
            -0.1621627246523,
        ),
        (
            39,
            224,
            "L39",
            81.92273905520,
            0.4326282367777,
            1.170997180126,
            0.6566621053272,
            -0.4180613497220,
            -0.08314949011155,
        ),
    ];
    let x = deterministic_hidden(7, 0);
    for (layer, expert, tag, sum_e, o0, o1, o100, o1024, o2047) in cases {
        let pack = std::path::PathBuf::from(format!(
            "L:/gsv_mirror/models/gsv-qwen4-35b-a3b/expert-pack/experts-{}.pack",
            tag
        ));
        if !pack.exists() {
            eprintln!("skip missing {}", pack.display());
            continue;
        }
        let rec = 589824u64 * 3;
        let off = (*expert as u64) * rec;
        let mut f = std::fs::File::open(&pack).expect("open pack");
        f.seek(SeekFrom::Start(off)).unwrap();
        let mut gate_b = vec![0u8; 589824];
        let mut up_b = vec![0u8; 589824];
        let mut down_b = vec![0u8; 589824];
        f.read_exact(&mut gate_b).unwrap();
        f.read_exact(&mut up_b).unwrap();
        f.read_exact(&mut down_b).unwrap();
        let gate = dequant(12, &gate_b).expect("dq gate");
        let up = dequant(12, &up_b).expect("dq up");
        let down = dequant(12, &down_b).expect("dq down");
        let g = matvec(512, 2048, &gate, &x);
        let u = matvec(512, 2048, &up, &x);
        let act: Vec<f64> = g
            .iter()
            .zip(u.iter())
            .map(|(gv, uv)| silu(*gv) * *uv)
            .collect();
        let out = matvec(2048, 512, &down, &act);
        assert!(
            out.iter().all(|v| v.is_finite()),
            "non-finite layer={layer} expert={expert}"
        );
        let sum: f64 = out.iter().sum();
        let tol = 1e-4;
        assert!(
            (sum - sum_e).abs() < tol,
            "sum layer={layer} expert={expert} got={sum} expected={sum_e}"
        );
        assert!((out[0] - o0).abs() < tol, "out0 layer={layer}");
        assert!((out[1] - o1).abs() < tol, "out1 layer={layer}");
        assert!((out[100] - o100).abs() < tol, "out100 layer={layer}");
        assert!((out[1024] - o1024).abs() < tol, "out1024 layer={layer}");
        assert!((out[2047] - o2047).abs() < tol, "out2047 layer={layer}");
    }
}

#[test]
#[ignore = "local evidence: reads Qwen4 expert pack from L:/gsv_mirror"]
fn qwen4_ffn_parity_anchors_l10_l20_l30() {
    use rusty_engine::quant::dequant;
    use std::io::{Read, Seek, SeekFrom};
    let cases: &[Qwen4Anchor] = &[
        (
            10,
            77,
            "L10",
            4.606093824265,
            -0.08977113209588,
            -0.07410142140800,
            -0.02027027189838,
            0.1212473013384,
            -0.0006822889712584,
        ),
        (
            20,
            19,
            "L20",
            -16.20101430465,
            0.3784181798516,
            0.04308666749577,
            -0.1139202280688,
            -0.02588878209591,
            -0.2052654033012,
        ),
        (
            30,
            208,
            "L30",
            -1.744387806242,
            -0.02928404634550,
            -0.07927897031556,
            0.2863092551470,
            0.1200377734350,
            -0.04732268377059,
        ),
    ];
    let x = deterministic_hidden(7, 0);
    for (layer, expert, tag, sum_e, o0, o1, o100, o1024, o2047) in cases {
        let pack = std::path::PathBuf::from(format!(
            "L:/gsv_mirror/models/gsv-qwen4-35b-a3b/expert-pack/experts-{}.pack",
            tag
        ));
        if !pack.exists() {
            eprintln!("skip missing {}", pack.display());
            continue;
        }
        let rec = 589824u64 * 3;
        let off = (*expert as u64) * rec;
        let mut f = std::fs::File::open(&pack).expect("open pack");
        f.seek(SeekFrom::Start(off)).unwrap();
        let mut gate_b = vec![0u8; 589824];
        let mut up_b = vec![0u8; 589824];
        let mut down_b = vec![0u8; 589824];
        f.read_exact(&mut gate_b).unwrap();
        f.read_exact(&mut up_b).unwrap();
        f.read_exact(&mut down_b).unwrap();
        let gate = dequant(12, &gate_b).expect("dq gate");
        let up = dequant(12, &up_b).expect("dq up");
        let down = dequant(12, &down_b).expect("dq down");
        let g = matvec(512, 2048, &gate, &x);
        let u = matvec(512, 2048, &up, &x);
        let act: Vec<f64> = g
            .iter()
            .zip(u.iter())
            .map(|(gv, uv)| silu(*gv) * *uv)
            .collect();
        let out = matvec(2048, 512, &down, &act);
        assert!(
            out.iter().all(|v| v.is_finite()),
            "non-finite layer={layer} expert={expert}"
        );
        let sum: f64 = out.iter().sum();
        let tol = 1e-4;
        assert!(
            (sum - sum_e).abs() < tol,
            "sum layer={layer} expert={expert} got={sum} expected={sum_e}"
        );
        assert!((out[0] - o0).abs() < tol, "out0 layer={layer}");
        assert!((out[1] - o1).abs() < tol, "out1 layer={layer}");
        assert!((out[100] - o100).abs() < tol, "out100 layer={layer}");
        assert!((out[1024] - o1024).abs() < tol, "out1024 layer={layer}");
        assert!((out[2047] - o2047).abs() < tol, "out2047 layer={layer}");
    }
}

#[test]
#[ignore = "local evidence: reads Qwen4 GGUF from data/models"]
fn qwen4_hc_tensors_loadable_smoke() {
    use rusty_engine::gguf::read_tensor_bytes;
    use rusty_engine::quant::dequant;
    let dir = qwen4_dir();
    let shard2 = dir.join("Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf");
    let shard3 = dir.join("Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf");
    let f2 = parse_file(&shard2, 64 * 1024).expect("parse shard2");
    let f3 = parse_file(&shard3, 64 * 1024).expect("parse shard3");
    // F32 norm (shard2)
    let norm = dequant(
        0,
        &read_tensor_bytes(&shard2, &f2, "blk.0.hc_attn_norm.weight").expect("norm"),
    )
    .expect("dq norm");
    assert_eq!(norm.len(), 8192);
    assert!(norm.iter().all(|v| v.is_finite()));
    // Q8_0 attn down/up (confirmed dtype=8, shard3)
    let down = dequant(
        8,
        &read_tensor_bytes(&shard3, &f3, "blk.0.hc_attn_down_inject.weight").expect("down"),
    )
    .expect("dq down");
    assert_eq!(down.len(), 8192 * 260);
    assert!(down.iter().all(|v| v.is_finite()));
    let up = dequant(
        8,
        &read_tensor_bytes(&shard3, &f3, "blk.0.hc_attn_up.weight").expect("up"),
    )
    .expect("dq up");
    assert_eq!(up.len(), 256 * 8192);
    assert!(up.iter().all(|v| v.is_finite()));
    // BF16 ffn tensors exist (dtype=30) - just check bytes are readable.
    let up_bf16 = read_tensor_bytes(&shard3, &f3, "blk.0.hc_ffn_up.weight").expect("bf16 up bytes");
    assert_eq!(up_bf16.len(), 256 * 8192 * 2);
}

#[test]
#[ignore = "local evidence: reads Qwen4 GGUF from data/models"]
fn qwen4_hc_mix_real_weight_sanity() {
    // Sanity only (no oracle parity): dequant real HC tensors, split fused down_inject
    // per llama.cpp master (down rows first, inject rows last), run formula reference.
    use rusty_engine::gguf::read_tensor_bytes;
    use rusty_engine::quant::dequant;
    let dir = qwen4_dir();
    let shard2 = dir.join("Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf");
    let shard3 = dir.join("Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf");
    let f2 = parse_file(&shard2, 64 * 1024).expect("parse shard2");
    let f3 = parse_file(&shard3, 64 * 1024).expect("parse shard3");
    let norm = dequant(
        0,
        &read_tensor_bytes(&shard2, &f2, "blk.0.hc_attn_norm.weight").expect("norm"),
    )
    .expect("dq");
    let down_inject = dequant(
        8,
        &read_tensor_bytes(&shard3, &f3, "blk.0.hc_attn_down_inject.weight").expect("di"),
    )
    .expect("dq");
    let up = dequant(
        8,
        &read_tensor_bytes(&shard3, &f3, "blk.0.hc_attn_up.weight").expect("up"),
    )
    .expect("dq");
    let n_embd = 2048usize;
    let hc = 4usize;
    let hc_dim = n_embd * hc;
    let hc_lr = 256usize;
    assert_eq!(norm.len(), hc_dim);
    assert_eq!(up.len(), hc_dim * hc_lr);
    assert_eq!(down_inject.len(), hc_dim * (hc_lr + hc));
    // Fused layout hypothesis (oracle-consistent): [down rows (hc_lr) | inject rows (hc)] over ne1, ne0 contiguous.
    let (down, inject_w) = down_inject.split_at(hc_dim * hc_lr);
    assert_eq!(down.len(), hc_dim * hc_lr);
    assert_eq!(inject_w.len(), hc_dim * hc);
    // synthetic wide residual
    let x: Vec<f64> = (0..hc_dim).map(|i| ((i as f64) * 0.001).sin()).collect();
    // local copy of formula reference (kept minimal)
    let eps = 1e-6f64;
    let mut xn = vec![0.0f64; hc_dim];
    for s in 0..hc {
        let base = s * n_embd;
        let mut ss = 0.0f64;
        for i in 0..n_embd {
            let v = x[base + i];
            ss += v * v;
        }
        let inv = 1.0 / ((ss / n_embd as f64) + eps).sqrt();
        for i in 0..n_embd {
            let idx = base + i;
            xn[idx] = x[idx] * inv * (norm[idx] as f64);
        }
    }
    let mut lo = vec![0.0f64; hc_lr];
    for r in 0..hc_lr {
        let mut s = 0.0f64;
        let row = &down[r * hc_dim..(r + 1) * hc_dim];
        for c in 0..hc_dim {
            s += (row[c] as f64) * xn[c];
        }
        let v = s / (hc as f64);
        lo[r] = v / (1.0 + (-v).exp());
    }
    let mut gate = vec![0.0f64; hc_dim];
    for r in 0..hc_dim {
        let mut s = 0.0f64;
        let row = &up[r * hc_lr..(r + 1) * hc_lr];
        for c in 0..hc_lr {
            s += (row[c] as f64) * lo[c];
        }
        gate[r] = 1.0 / (1.0 + (-s).exp());
    }
    let mut mixed = vec![0.0f64; n_embd];
    for s in 0..hc {
        let base = s * n_embd;
        for i in 0..n_embd {
            mixed[i] += xn[base + i] * gate[base + i];
        }
    }
    for v in &mut mixed {
        *v /= hc as f64;
    }
    let mut inject = vec![0.0f64; hc];
    for r in 0..hc {
        let mut s = 0.0f64;
        let row = &inject_w[r * hc_dim..(r + 1) * hc_dim];
        for c in 0..hc_dim {
            s += (row[c] as f64) * xn[c];
        }
        inject[r] = s / (hc as f64);
    }
    assert!(mixed.iter().all(|v| v.is_finite()));
    assert!(inject.iter().all(|v| v.is_finite()));
    // Combine sanity (formula-only, real inject from real weights): residual + block_out * 2*sigmoid(inject_s)
    let block_out: Vec<f64> = (0..n_embd)
        .map(|i| ((i as f64) * 0.002).cos() * 0.01)
        .collect();
    let mut combined = x.clone();
    for (s, inj) in inject.iter().enumerate().take(hc) {
        let w = (1.0 / (1.0 + (-*inj).exp())) * 2.0;
        let base = s * n_embd;
        for i in 0..n_embd {
            combined[base + i] += block_out[i] * w;
        }
    }
    assert!(combined.iter().all(|v| v.is_finite()));
    let max_abs_delta = combined
        .iter()
        .zip(x.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(max_abs_delta > 0.0, "combine should modify residual");
    eprintln!(
        "HC sanity mixed_sum={} inject={:?} mixed0={} mixed2047={} combine_delta_max={}",
        mixed.iter().sum::<f64>(),
        inject,
        mixed[0],
        mixed[n_embd - 1],
        max_abs_delta
    );
}

#[test]
#[ignore = "local evidence: reads Qwen4 GGUF from data/models"]
fn qwen4_ssm_tensors_loadable_smoke() {
    use rusty_engine::gguf::read_tensor_bytes;
    use rusty_engine::quant::dequant;
    let dir = qwen4_dir();
    let shard3 = dir.join("Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf");
    let f3 = parse_file(&shard3, 64 * 1024).expect("parse shard3");
    // shard3 (dtypes confirmed via moe-gguf-tensors)
    let ssm_out = dequant(
        8,
        &read_tensor_bytes(&shard3, &f3, "blk.0.ssm_out.weight").expect("ssm_out"),
    )
    .expect("dq");
    assert_eq!(ssm_out.len(), 4096 * 2048);
    let ssm_norm = dequant(
        0,
        &read_tensor_bytes(&shard3, &f3, "blk.0.ssm_norm.weight").expect("norm"),
    )
    .expect("dq");
    assert_eq!(ssm_norm.len(), 128);
    let conv = dequant(
        0,
        &read_tensor_bytes(&shard3, &f3, "blk.0.ssm_conv1d.weight").expect("conv"),
    )
    .expect("dq");
    assert_eq!(conv.len(), 4 * 8192);
    let a = dequant(
        0,
        &read_tensor_bytes(&shard3, &f3, "blk.0.ssm_a").expect("a"),
    )
    .expect("dq");
    assert_eq!(a.len(), 32);
    let dt = dequant(
        0,
        &read_tensor_bytes(&shard3, &f3, "blk.0.ssm_dt.bias").expect("dt"),
    )
    .expect("dq");
    assert_eq!(dt.len(), 32);
    let ba = dequant(
        30,
        &read_tensor_bytes(&shard3, &f3, "blk.0.ssm_beta_alpha.weight").expect("ba"),
    )
    .expect("dq");
    assert_eq!(ba.len(), 2048 * 64);
    // shard3: fused qkv_gate (Q8_0 dtype 8)
    let qkv = read_tensor_bytes(&shard3, &f3, "blk.0.attn_qkv_gate.weight").expect("qkv bytes");
    assert_eq!(qkv.len(), 2048 * 12288 / 32 * 34);
    assert!(ssm_out.iter().all(|v| v.is_finite()));
}

#[test]
#[ignore = "local evidence: reads Qwen4 GGUF from data/models"]
fn qwen4_ssm_beta_alpha_split_sanity() {
    // Sanity only (no oracle parity): split fused beta_alpha per llama.cpp qwen4exp
    // build_layer_attn_linear: first num_v_heads rows = beta, next = alpha.
    use rusty_engine::gguf::read_tensor_bytes;
    use rusty_engine::quant::dequant;
    let dir = qwen4_dir();
    let shard3 = dir.join("Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf");
    let f3 = parse_file(&shard3, 64 * 1024).expect("parse shard3");
    let ba = dequant(
        30,
        &read_tensor_bytes(&shard3, &f3, "blk.0.ssm_beta_alpha.weight").expect("ba"),
    )
    .expect("dq");
    let n_embd = 2048usize;
    let num_v_heads = 32usize;
    let rows = num_v_heads * 2;
    assert_eq!(ba.len(), n_embd * rows);
    let (beta_w, alpha_w) = ba.split_at(n_embd * num_v_heads);
    assert_eq!(beta_w.len(), n_embd * num_v_heads);
    assert_eq!(alpha_w.len(), n_embd * num_v_heads);
    assert!(beta_w.iter().all(|v| v.is_finite()));
    assert!(alpha_w.iter().all(|v| v.is_finite()));
    // Synthetic projection sanity: y = W*x for one token (x len 2048).
    let x: Vec<f64> = (0..n_embd).map(|i| ((i as f64) * 0.001).sin()).collect();
    let mut beta = vec![0.0f64; num_v_heads];
    let mut alpha = vec![0.0f64; num_v_heads];
    for r in 0..num_v_heads {
        let brow = &beta_w[r * n_embd..(r + 1) * n_embd];
        let arow = &alpha_w[r * n_embd..(r + 1) * n_embd];
        let mut sb = 0.0f64;
        let mut sa = 0.0f64;
        for c in 0..n_embd {
            sb += (brow[c] as f64) * x[c];
            sa += (arow[c] as f64) * x[c];
        }
        beta[r] = 1.0 / (1.0 + (-sb).exp()); // oracle: sigmoid(beta)
        alpha[r] = sa; // raw alpha (softplus applied later with dt/a)
    }
    assert!(beta.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
    assert!(alpha.iter().all(|v| v.is_finite()));
    eprintln!(
        "beta_alpha sanity beta0={} beta31={} alpha0={} alpha31={}",
        beta[0], beta[31], alpha[0], alpha[31]
    );
}

#[test]
#[ignore = "local evidence: reads Qwen4 GGUF from data/models"]
fn qwen4_ssm_gate_formula_sanity() {
    // Sanity only (no oracle parity). Formula from llama.cpp qwen4exp:
    // beta=sigmoid(beta_proj), alpha_biased=alpha_proj+ssm_dt.bias,
    // gate=softplus(alpha_biased)*ssm_a  (ssm_a stores -A_log.exp() factor).
    use rusty_engine::gguf::read_tensor_bytes;
    use rusty_engine::quant::dequant;
    let dir = qwen4_dir();
    let shard3 = dir.join("Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf");
    let f3 = parse_file(&shard3, 64 * 1024).expect("parse shard3");
    let ba = dequant(
        30,
        &read_tensor_bytes(&shard3, &f3, "blk.0.ssm_beta_alpha.weight").expect("ba"),
    )
    .expect("dq");
    let dt = dequant(
        0,
        &read_tensor_bytes(&shard3, &f3, "blk.0.ssm_dt.bias").expect("dt"),
    )
    .expect("dq");
    let a = dequant(
        0,
        &read_tensor_bytes(&shard3, &f3, "blk.0.ssm_a").expect("a"),
    )
    .expect("dq");
    let n_embd = 2048usize;
    let n_v = 32usize;
    assert_eq!(ba.len(), n_embd * n_v * 2);
    assert_eq!(dt.len(), n_v);
    assert_eq!(a.len(), n_v);
    let (beta_w, alpha_w) = ba.split_at(n_embd * n_v);
    let x: Vec<f64> = (0..n_embd).map(|i| ((i as f64) * 0.001).sin()).collect();
    let mut gate = vec![0.0f64; n_v];
    let mut beta = vec![0.0f64; n_v];
    for r in 0..n_v {
        let mut sb = 0.0f64;
        let mut sa = 0.0f64;
        let brow = &beta_w[r * n_embd..(r + 1) * n_embd];
        let arow = &alpha_w[r * n_embd..(r + 1) * n_embd];
        for c in 0..n_embd {
            sb += (brow[c] as f64) * x[c];
            sa += (arow[c] as f64) * x[c];
        }
        beta[r] = 1.0 / (1.0 + (-sb).exp());
        let alpha_biased = sa + (dt[r] as f64);
        let softplus = if alpha_biased > 20.0 {
            alpha_biased
        } else {
            (1.0 + alpha_biased.exp()).ln()
        };
        gate[r] = softplus * (a[r] as f64);
    }
    assert!(beta.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
    assert!(gate.iter().all(|v| v.is_finite()));
    eprintln!(
        "gate sanity gate0={} gate31={} beta0={} a0={} dt0={}",
        gate[0], gate[31], beta[0], a[0], dt[0]
    );
}

#[test]
#[ignore = "local evidence: reads Qwen4 GGUF from data/models"]
fn qwen4_hc_ffn_mix_real_weight_sanity() {
    // Sanity only (no oracle parity): blk0 FFN HC tensors (BF16 down_inject/up).
    use rusty_engine::gguf::read_tensor_bytes;
    use rusty_engine::quant::dequant;
    let dir = qwen4_dir();
    let shard3 = dir.join("Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf");
    let f3 = parse_file(&shard3, 64 * 1024).expect("parse shard3");
    let norm = dequant(
        0,
        &read_tensor_bytes(&shard3, &f3, "blk.0.hc_ffn_norm.weight").expect("norm"),
    )
    .expect("dq");
    let down_inject = dequant(
        30,
        &read_tensor_bytes(&shard3, &f3, "blk.0.hc_ffn_down_inject.weight").expect("di"),
    )
    .expect("dq");
    let up = dequant(
        30,
        &read_tensor_bytes(&shard3, &f3, "blk.0.hc_ffn_up.weight").expect("up"),
    )
    .expect("dq");
    let n_embd = 2048usize;
    let hc = 4usize;
    let hc_dim = n_embd * hc;
    let hc_lr = 256usize;
    assert_eq!(norm.len(), hc_dim);
    assert_eq!(down_inject.len(), hc_dim * (hc_lr + hc));
    assert_eq!(up.len(), hc_dim * hc_lr);
    let (down, inject_w) = down_inject.split_at(hc_dim * hc_lr);
    let x: Vec<f64> = (0..hc_dim).map(|i| ((i as f64) * 0.001).sin()).collect();
    let eps = 1e-6f64;
    let mut xn = vec![0.0f64; hc_dim];
    for s in 0..hc {
        let base = s * n_embd;
        let mut ss = 0.0f64;
        for i in 0..n_embd {
            let v = x[base + i];
            ss += v * v;
        }
        let inv = 1.0 / ((ss / n_embd as f64) + eps).sqrt();
        for i in 0..n_embd {
            let idx = base + i;
            xn[idx] = x[idx] * inv * (norm[idx] as f64);
        }
    }
    let mut lo = vec![0.0f64; hc_lr];
    for r in 0..hc_lr {
        let mut sacc = 0.0f64;
        let row = &down[r * hc_dim..(r + 1) * hc_dim];
        for c in 0..hc_dim {
            sacc += (row[c] as f64) * xn[c];
        }
        let v = sacc / (hc as f64);
        lo[r] = v / (1.0 + (-v).exp());
    }
    let mut gate = vec![0.0f64; hc_dim];
    for r in 0..hc_dim {
        let mut sacc = 0.0f64;
        let row = &up[r * hc_lr..(r + 1) * hc_lr];
        for c in 0..hc_lr {
            sacc += (row[c] as f64) * lo[c];
        }
        gate[r] = 1.0 / (1.0 + (-sacc).exp());
    }
    let mut mixed = vec![0.0f64; n_embd];
    for s in 0..hc {
        let base = s * n_embd;
        for i in 0..n_embd {
            mixed[i] += xn[base + i] * gate[base + i];
        }
    }
    for v in &mut mixed {
        *v /= hc as f64;
    }
    let mut inject = vec![0.0f64; hc];
    for r in 0..hc {
        let mut sacc = 0.0f64;
        let row = &inject_w[r * hc_dim..(r + 1) * hc_dim];
        for c in 0..hc_dim {
            sacc += (row[c] as f64) * xn[c];
        }
        inject[r] = sacc / (hc as f64);
    }
    assert!(mixed.iter().all(|v| v.is_finite()));
    assert!(inject.iter().all(|v| v.is_finite()));
    eprintln!(
        "HC ffn sanity mixed_sum={} inject={:?} mixed0={} mixed2047={}",
        mixed.iter().sum::<f64>(),
        inject,
        mixed[0],
        mixed[n_embd - 1]
    );
}

#[test]
#[ignore = "local evidence: reads Qwen4 GGUF from data/models"]
fn qwen4_ssm_norm_real_weight_sanity() {
    // Sanity only (no oracle parity): blk0 ssm_norm is per-head RMSNorm weight [head_v_dim=128].
    use rusty_engine::gguf::read_tensor_bytes;
    use rusty_engine::quant::dequant;
    let dir = qwen4_dir();
    let shard3 = dir.join("Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf");
    let f3 = parse_file(&shard3, 64 * 1024).expect("parse shard3");
    let norm = dequant(
        0,
        &read_tensor_bytes(&shard3, &f3, "blk.0.ssm_norm.weight").expect("norm"),
    )
    .expect("dq");
    assert_eq!(norm.len(), 128);
    assert!(norm.iter().all(|v| v.is_finite()));
    let x: Vec<f64> = (0..128).map(|i| ((i as f64) * 0.01).cos()).collect();
    let mut ss = 0.0f64;
    for v in &x {
        ss += v * v;
    }
    let inv = 1.0 / ((ss / 128.0) + 1e-6f64).sqrt();
    let y: Vec<f64> = x
        .iter()
        .zip(norm.iter())
        .map(|(v, w)| v * inv * (*w as f64))
        .collect();
    assert!(y.iter().all(|v| v.is_finite()));
    eprintln!(
        "ssm_norm sanity sum={} y0={} y127={}",
        y.iter().sum::<f64>(),
        y[0],
        y[127]
    );
}

#[test]
#[ignore = "local evidence: reads Qwen4 GGUF from data/models"]
fn qwen4_moe_expert_dtype_evidence() {
    let dir = qwen4_dir();
    let shard2 = dir.join("Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf");
    let shard3 = dir.join("Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf");
    let f2 = parse_file(&shard2, 64 * 1024).expect("parse shard2");
    let f3 = parse_file(&shard3, 64 * 1024).expect("parse shard3");
    let tensors: Vec<_> = f2.tensors.iter().chain(f3.tensors.iter()).collect();
    for name in [
        "blk.0.ffn_gate_exps.weight",
        "blk.0.ffn_up_exps.weight",
        "blk.0.ffn_down_exps.weight",
        "blk.0.ffn_gate_shexp.weight",
        "blk.0.ffn_up_shexp.weight",
        "blk.0.ffn_down_shexp.weight",
        "blk.0.ffn_gate_inp.weight",
    ] {
        let t = tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        eprintln!(
            "DTYPE {} ggml_type={} dtype={:?} dims={:?}",
            name, t.ggml_type, t.dtype, t.dims
        );
    }
}

#[test]
#[ignore = "local evidence: reads Qwen4 GGUF from data/models"]
fn qwen4_qkv_gate_conv_structural_sanity() {
    // Structural/non-oracle only: confirms fused qkv_gate + conv1d layout facts.
    // No MTP. Routed MoE experts remain Q4_K (see qwen4_moe_expert_dtype_evidence).
    let dir = qwen4_dir();
    let shard3 = dir.join("Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf");
    let f3 = parse_file(&shard3, 64 * 1024).expect("parse shard3");
    let qkv = f3
        .tensors
        .iter()
        .find(|t| t.name == "blk.0.attn_qkv_gate.weight")
        .expect("qkv_gate");
    eprintln!(
        "QKV_GATE ggml_type={} dtype={:?} dims={:?} offset={} ",
        qkv.ggml_type, qkv.dtype, qkv.dims, qkv.offset
    );
    assert_eq!(qkv.ggml_type, 8); // Q8_0
    assert_eq!(qkv.dims, vec![2048usize, 12288usize]);
    let conv = f3
        .tensors
        .iter()
        .find(|t| t.name == "blk.0.ssm_conv1d.weight")
        .expect("conv1d");
    eprintln!(
        "SSM_CONV1D ggml_type={} dtype={:?} dims={:?} offset={}",
        conv.ggml_type, conv.dtype, conv.dims, conv.offset
    );
    assert_eq!(conv.dims, vec![4usize, 8192usize]);
    let a = f3
        .tensors
        .iter()
        .find(|t| t.name == "blk.0.ssm_a")
        .expect("ssm_a");
    let dt = f3
        .tensors
        .iter()
        .find(|t| t.name == "blk.0.ssm_dt.bias")
        .expect("dt");
    let ba = f3
        .tensors
        .iter()
        .find(|t| t.name == "blk.0.ssm_beta_alpha.weight")
        .expect("beta_alpha");
    eprintln!(
        "SSM_A ggml_type={} dtype={:?} dims={:?}",
        a.ggml_type, a.dtype, a.dims
    );
    eprintln!(
        "SSM_DT_BIAS ggml_type={} dtype={:?} dims={:?}",
        dt.ggml_type, dt.dtype, dt.dims
    );
    eprintln!(
        "SSM_BETA_ALPHA ggml_type={} dtype={:?} dims={:?}",
        ba.ggml_type, ba.dtype, ba.dims
    );
    assert_eq!(a.dims, vec![32usize]);
    assert_eq!(dt.dims, vec![32usize]);
    assert_eq!(ba.dims, vec![2048usize, 64usize]);
}

#[test]
#[ignore = "local evidence: reads Qwen4 GGUF from data/models"]
fn qwen4_embed_output_structural_sanity() {
    // Structural/non-oracle only. No MTP.
    let dir = qwen4_dir();
    let shard2 = dir.join("Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf");
    let shard3 = dir.join("Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf");
    let f2 = parse_file(&shard2, 1024 * 1024).expect("parse shard2");
    let f3 = parse_file(&shard3, 1024 * 1024).expect("parse shard3");
    let tensors: Vec<_> = f2.tensors.iter().chain(f3.tensors.iter()).collect();
    for name in [
        "token_embd.weight",
        "per_layer_token_embd.weight",
        "output.weight",
        "output_norm.weight",
        "output_hc_norm.weight",
        "output_hc_down.weight",
        "output_hc_up.weight",
    ] {
        if let Some(t) = tensors.iter().find(|t| t.name == name) {
            eprintln!(
                "DTYPE {} ggml_type={} dtype={:?} dims={:?}",
                name, t.ggml_type, t.dtype, t.dims
            );
        } else {
            eprintln!("MISSING {}", name);
        }
    }
}

#[test]
#[ignore = "local evidence: reads Qwen4 GGUF metadata from data/models"]
fn qwen4_routed_expert_inventory() {
    // Metadata-only inventory. No MTP. No 20GB weight load.
    let dir = qwen4_dir();
    let shard2 = dir.join("Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf");
    let shard3 = dir.join("Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf");
    let f2 = parse_file(&shard2, 1024 * 1024).expect("parse shard2");
    let f3 = parse_file(&shard3, 1024 * 1024).expect("parse shard3");
    let tensors: Vec<_> = f2.tensors.iter().chain(f3.tensors.iter()).collect();
    let mut layers = std::collections::BTreeSet::new();
    let mut routed = 0usize;
    let mut shexp = 0usize;
    let mut non_q4k_routed = Vec::new();
    for t in &tensors {
        let n = &t.name;
        if n.contains("ffn_gate_exps.weight")
            || n.contains("ffn_up_exps.weight")
            || n.contains("ffn_down_exps.weight")
        {
            routed += 1;
            if t.ggml_type != 12 {
                non_q4k_routed.push(format!("{} type={}", n, t.ggml_type));
            }
            if let Some(rest) = n.strip_prefix("blk.") {
                if let Some(num) = rest.split('.').next() {
                    if let Ok(v) = num.parse::<usize>() {
                        layers.insert(v);
                    }
                }
            }
        }
        if n.contains("ffn_gate_shexp.weight")
            || n.contains("ffn_up_shexp.weight")
            || n.contains("ffn_down_shexp.weight")
        {
            shexp += 1;
        }
    }
    eprintln!(
        "ROUTED_EXPERT_TENSORS={routed} SHEXP_TENSORS={shexp} LAYERS={}",
        layers.len()
    );
    eprintln!("LAYERS_PRESENT={:?}", layers);
    eprintln!("NON_Q4K_ROUTED={:?}", non_q4k_routed);
    assert!(
        non_q4k_routed.is_empty(),
        "routed experts must be Q4_K only"
    );
}

#[test]
#[ignore = "local evidence: reads Qwen4 GGUF metadata from data/models"]
fn qwen4_metadata_keys_for_block_dims() {
    // Metadata-only. No MTP. No 20GB weight load.
    let dir = qwen4_dir();
    let shard1 = dir.join("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf");
    let f1 = parse_file(&shard1, 32 * 1024 * 1024).expect("parse shard1");
    let mut items = f1.metadata.clone();
    items.sort_by(|a, b| a.0.cmp(&b.0));
    for (k, v) in &items {
        let lk = k.to_ascii_lowercase();
        let is_qwen4 = lk.contains("qwen4");
        let is_arch = lk.contains("expert")
            || lk.contains("ssm")
            || lk.contains("linear")
            || lk.contains("head")
            || lk.contains("rope")
            || lk.contains("layer")
            || lk.contains("context")
            || lk.contains("embedding");
        let is_token = (lk.contains("token") || lk.contains("vocab"))
            && !lk.contains("tokens")
            && !lk.contains("merges")
            && !lk.contains("scores");
        if is_qwen4 || is_arch || is_token {
            eprintln!("META {} = {:?}", k, v);
        }
    }
}

#[test]
#[ignore = "local evidence: reads Qwen4 GGUF metadata+tensors from data/models"]
fn qwen4_qkv_gate_dim_arithmetic() {
    // Arithmetic only, no semantic claim. No MTP.
    let dir = qwen4_dir();
    let shard1 = dir.join("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf");
    let shard3 = dir.join("Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf");
    let f1 = parse_file(&shard1, 32 * 1024 * 1024).expect("parse shard1");
    let f3 = parse_file(&shard3, 1024 * 1024).expect("parse shard3");
    let get_u32 = |name: &str| -> u32 {
        for (k, v) in &f1.metadata {
            if k == name {
                if let rusty_engine::gguf::Value::U32(x) = v {
                    return *x;
                }
                if let rusty_engine::gguf::Value::I32(x) = v {
                    return *x as u32;
                }
            }
        }
        panic!("missing meta {name}");
    };
    let embd = get_u32("qwen4exp.embedding_length");
    let inner = get_u32("qwen4exp.ssm.inner_size");
    let state = get_u32("qwen4exp.ssm.state_size");
    let groups = get_u32("qwen4exp.ssm.group_count");
    let dt_rank = get_u32("qwen4exp.ssm.time_step_rank");
    let heads = get_u32("qwen4exp.attention.head_count");
    let kv = get_u32("qwen4exp.attention.head_count_kv");
    let key_len = get_u32("qwen4exp.attention.key_length");
    let val_len = get_u32("qwen4exp.attention.value_length");
    let qkv = f3
        .tensors
        .iter()
        .find(|t| t.name == "blk.0.attn_qkv_gate.weight")
        .unwrap();
    let conv = f3
        .tensors
        .iter()
        .find(|t| t.name == "blk.0.ssm_conv1d.weight")
        .unwrap();
    let ba = f3
        .tensors
        .iter()
        .find(|t| t.name == "blk.0.ssm_beta_alpha.weight")
        .unwrap();
    eprintln!("embd={embd} inner={inner} state={state} groups={groups} dt_rank={dt_rank} heads={heads} kv={kv} key_len={key_len} val_len={val_len}");
    eprintln!("qkv_gate dims={:?} out={}", qkv.dims, qkv.dims[1]);
    eprintln!("conv dims={:?}", conv.dims);
    eprintln!("beta_alpha dims={:?}", ba.dims);
    eprintln!("qkv_out/inner={}", qkv.dims[1] as u32 / inner);
    eprintln!("conv_channels={}", conv.dims[1]);
    eprintln!("beta_alpha_rows={}", ba.dims[1]);
    assert_eq!(qkv.dims[1] as u32, inner * 3);
    assert_eq!(conv.dims[1] as u32, inner * 2);
    assert_eq!(ba.dims[1] as u32, dt_rank * 2);
}

#[test]
#[ignore = "local evidence: reads Qwen4 GGUF metadata from data/models"]
fn qwen4_qkv_gate_split_contract_source_grounded() {
    // Source-grounded (no runtime oracle): vendored llama.cpp b12969 (74e7f446)
    // src/models/qwen4exp.cpp build_qkvz + build_layer_attn_linear.
    // qkvz = mm(wqkv_z, x) -> [qkv_mixed | z]
    //   n_z   = ssm_d_state * ssm_dt_rank        (= 4096)
    //   n_qkv = out - n_z                         (= 8192)
    // qkv_mixed conv(SiLU) then split into q,k,v:
    //   q = head_k_dim * num_k_heads  (= 2048)
    //   k = head_k_dim * num_k_heads  (= 2048)
    //   v = head_v_dim * num_v_heads  (= 4096)
    // conv_channels = q+k+v = 2*state*groups + state*dt_rank = 8192
    // beta_alpha = mm(ssm_beta_alpha_cat, x) -> [beta | alpha], each dt_rank rows.
    // No MTP. No semantic claim beyond llama.cpp source mapping.
    let dir = qwen4_dir();
    let shard1 = dir.join("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf");
    let f1 = parse_file(&shard1, 32 * 1024 * 1024).expect("parse shard1");
    let get_u32 = |name: &str| -> u32 {
        for (k, v) in &f1.metadata {
            if k == name {
                if let rusty_engine::gguf::Value::U32(x) = v {
                    return *x;
                }
                if let rusty_engine::gguf::Value::I32(x) = v {
                    return *x as u32;
                }
            }
        }
        panic!("missing meta {name}");
    };
    let inner = get_u32("qwen4exp.ssm.inner_size");
    let state = get_u32("qwen4exp.ssm.state_size"); // head_k_dim == head_v_dim
    let groups = get_u32("qwen4exp.ssm.group_count"); // num_k_heads
    let dt_rank = get_u32("qwen4exp.ssm.time_step_rank"); // num_v_heads

    let head_k_dim = state;
    let head_v_dim = state;
    let num_k_heads = groups;
    let num_v_heads = dt_rank;

    let n_z = state * dt_rank;
    let n_q = head_k_dim * num_k_heads;
    let n_k = head_k_dim * num_k_heads;
    let n_v = head_v_dim * num_v_heads;
    let n_qkv = n_q + n_k + n_v;
    let qkv_gate_out = n_qkv + n_z;

    eprintln!("n_q={n_q} n_k={n_k} n_v={n_v} n_z={n_z} n_qkv={n_qkv} qkv_gate_out={qkv_gate_out}");
    eprintln!("inner={inner} d_inner_check={}", head_v_dim * num_v_heads);

    assert_eq!(
        head_v_dim * num_v_heads,
        inner,
        "d_inner == head_v_dim*num_v_heads"
    );
    assert_eq!(n_v, inner);
    assert_eq!(n_qkv, inner * 2);
    assert_eq!(n_z, inner); // 128*32 == 4096 == inner in this model
    assert_eq!(qkv_gate_out, inner * 3);
    // beta/alpha split
    let n_beta = num_v_heads;
    let n_alpha = num_v_heads;
    assert_eq!(n_beta + n_alpha, dt_rank * 2);
    // conv input channels
    let conv_channels = n_q + n_k + n_v;
    assert_eq!(conv_channels, n_qkv);
}

#[test]
#[ignore = "local evidence: reads Qwen4 GGUF tensor inventory from data/models"]
fn qwen4_hc_ple_ssm_tensor_inventory() {
    // Source-grounded shape contract (no runtime oracle, no MTP).
    let dir = qwen4_dir();
    let shard1 = dir.join("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf");
    let shard3 = dir.join("Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf");
    let f1 = parse_file(&shard1, 32 * 1024 * 1024).expect("parse shard1");
    let f3 = parse_file(&shard3, 1024 * 1024).expect("parse shard3");
    let mut all = f1.tensors.clone();
    all.extend(f3.tensors.clone());

    for t in &all {
        if (t.name.contains("hc_")
            || t.name.contains("ple_")
            || t.name.contains("ssm_")
            || t.name.contains("attn_qkv")
            || t.name.contains("attn_q.")
            || t.name.contains("attn_output"))
            && (t.name.starts_with("blk.0.")
                || t.name.starts_with("blk.3.")
                || t.name.starts_with("output.")
                || t.name.starts_with("token_embd"))
        {
            eprintln!("{} dims={:?} type={:?}", t.name, t.dims, t.ggml_type);
        }
    }

    let find = |name: &str| all.iter().find(|t| t.name == name);

    // probe known names (tolerant: tensors may be in shard2)
    for name in [
        "blk.0.hc_attn_norm.weight",
        "blk.0.hc_attn_up.weight",
        "blk.0.hc_attn_down_inject.weight",
        "blk.0.hc_ffn_norm.weight",
        "blk.0.hc_ffn_up.weight",
        "blk.0.hc_ffn_down_inject.weight",
    ] {
        if let Some(t) = find(name) {
            eprintln!("{name} dims={:?} type={:?}", t.dims, t.ggml_type);
        }
    }

    // PLE tensors
    let _ple_key = find("blk.0.ple_key.weight");
    // PLE/SSM/full-attn probes (tolerant: shard2 may hold some)
    for name in [
        "blk.0.ple_key.weight",
        "blk.0.ple_value.weight",
        "blk.0.ple_conv1d.weight",
        "blk.0.ple_norm_key.weight",
        "blk.0.ple_norm_query.weight",
        "blk.0.ple_norm_conv.weight",
        "blk.0.attn_qkv_gate.weight",
        "blk.0.ssm_conv1d.weight",
        "blk.0.ssm_dt.bias",
        "blk.0.ssm_a",
        "blk.0.ssm_beta_alpha.weight",
        "blk.0.ssm_norm.weight",
        "blk.0.ssm_out.weight",
        "blk.3.attn_q.weight",
        "blk.3.attn_output.weight",
    ] {
        if let Some(t) = find(name) {
            eprintln!("{name} dims={:?} type={:?}", t.dims, t.ggml_type);
        } else {
            eprintln!("{name} MISSING_IN_SHARD1_3");
        }
    }
}

#[test]
#[ignore = "local evidence: reads Qwen4 GGUF tensor metadata from data/models"]
fn qwen4_required_tensor_presence_contract() {
    use rusty_engine::qwen4exp_contract::*;
    let dir = qwen4_dir();
    let mut names = std::collections::BTreeSet::new();
    for shard in [
        "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
        "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
        "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
    ] {
        let p = dir.join(shard);
        let f = parse_file(&p, 32 * 1024 * 1024).expect("parse shard");
        for t in f.tensors.iter() {
            names.insert(t.name.clone());
        }
    }

    let has = |n: &str| names.contains(n);
    for n in [
        TN_TOKEN_EMBD,
        TN_OUTPUT,
        TN_PER_LAYER_TOKEN_EMBD,
        TN_OUTPUT_HC_NORM,
        TN_OUTPUT_HC_DOWN,
        TN_OUTPUT_HC_UP,
    ] {
        eprintln!("global {n} present={}", has(n));
        assert!(has(n), "missing {n}");
    }

    for n in [
        tn_attn_qkv_gate(0),
        tn_ssm_conv1d(0),
        tn_ssm_dt_bias(0),
        tn_ssm_a(0),
        tn_ssm_beta_alpha(0),
        tn_ssm_norm(0),
        tn_ssm_out(0),
    ] {
        assert!(has(&n), "missing {n}");
    }
    for n in [
        tn_hc_attn_norm(0),
        tn_hc_attn_up(0),
        tn_hc_attn_down_inject(0),
        tn_hc_ffn_norm(0),
        tn_hc_ffn_up(0),
        tn_hc_ffn_down_inject(0),
    ] {
        assert!(has(&n), "missing {n}");
    }
    for n in [
        tn_ffn_gate_inp(0),
        tn_ffn_gate_exps(0),
        tn_ffn_up_exps(0),
        tn_ffn_down_exps(0),
        tn_ffn_gate_inp_shexp(0),
        tn_ffn_gate_shexp(0),
        tn_ffn_up_shexp(0),
        tn_ffn_down_shexp(0),
    ] {
        assert!(has(&n), "missing {n}");
    }
    for n in [
        tn_attn_q(3),
        tn_attn_k(3),
        tn_attn_v(3),
        tn_attn_output(3),
        tn_attn_q_norm(3),
        tn_attn_k_norm(3),
    ] {
        assert!(has(&n), "missing {n}");
    }
}
