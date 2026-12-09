//! Minimal qwen4exp runtime primitives (source-grounded, no MTP).
//! Semantics from vendored llama.cpp b12969 qwen4exp.cpp / delta-net-base.cpp / models.h.
//! No oracle parity claim.

use crate::qwen4exp_contract::Qwen4ExpDims;

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn softplus(x: f32) -> f32 {
    // numerically stable enough for small test values
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// GGUF-style GDN L2 norm used by qwen4exp:
/// `scale(rms_norm(x, eps/n), 1/sqrt(n))`, n = x.len().
pub fn gdn_l2_norm(x: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    if n == 0.0 {
        return Vec::new();
    }
    let ss = x.iter().map(|v| v * v).sum::<f32>() / n;
    let inv = 1.0 / (ss + eps / n).sqrt();
    let scale = 1.0 / n.sqrt();
    x.iter().map(|v| v * inv * scale).collect()
}

/// Split fused qkvz output [qkv_mixed | z] by rows (row-major, row width = row_width).
/// Returns (qkv_mixed, z).
pub fn split_qkvz(
    qkvz: &[f32],
    qkv_rows: usize,
    z_rows: usize,
    row_width: usize,
) -> (Vec<f32>, Vec<f32>) {
    let qkv_len = qkv_rows * row_width;
    let z_len = z_rows * row_width;
    assert!(qkvz.len() >= qkv_len + z_len);
    (
        qkvz[..qkv_len].to_vec(),
        qkvz[qkv_len..qkv_len + z_len].to_vec(),
    )
}

/// Split qkv_mixed into q,k,v by row groups.
pub fn split_qkv(
    qkv: &[f32],
    q_rows: usize,
    k_rows: usize,
    v_rows: usize,
    row_width: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let q_len = q_rows * row_width;
    let k_len = k_rows * row_width;
    let v_len = v_rows * row_width;
    assert!(qkv.len() >= q_len + k_len + v_len);
    let q = qkv[..q_len].to_vec();
    let k = qkv[q_len..q_len + k_len].to_vec();
    let v = qkv[q_len + k_len..q_len + k_len + v_len].to_vec();
    (q, k, v)
}

/// beta = sigmoid(beta_raw), gate = softplus(alpha + dt_bias) * ssm_a
/// (llama.cpp qwen4exp: `gate = ggml_mul(alpha_softplus, model.layers[il].ssm_a)`; comment notes -A_log.exp() * softplus)
pub fn compute_beta_gate(
    beta_raw: &[f32],
    alpha: &[f32],
    dt_bias: &[f32],
    ssm_a: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(beta_raw.len(), alpha.len());
    assert_eq!(alpha.len(), dt_bias.len());
    assert_eq!(alpha.len(), ssm_a.len());
    let beta = beta_raw.iter().map(|&x| sigmoid(x)).collect();
    let gate = alpha
        .iter()
        .zip(dt_bias)
        .zip(ssm_a)
        .map(|((&a, &dt), &a_t)| softplus(a + dt) * a_t)
        .collect();
    (beta, gate)
}

/// Convenience wrapper using contract dims (row_width = tokens*seqs in flattened form; caller controls layout).
pub fn dims_check(d: &Qwen4ExpDims) {
    assert_eq!(d.qkv_gate_out_rows(), d.qkv_rows() + d.qkv_gate_z_rows());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4exp_contract::QWEN4_35B_A3B_DIMS;

    #[test]
    fn gdn_l2_norm_scales() {
        let x = vec![3.0f32, 4.0];
        let y = gdn_l2_norm(&x, 1e-6);
        // rms = sqrt((9+16)/2)=sqrt(12.5), inv=1/sqrt(12.5+eps/2), scale=1/sqrt(2)
        assert_eq!(y.len(), 2);
        let n = 2.0f32;
        let ss = (9.0 + 16.0) / n;
        let expected0 = 3.0 / (ss + 1e-6 / n).sqrt() / n.sqrt();
        assert!((y[0] - expected0).abs() < 1e-6);
        assert!((y[1] / y[0] - 4.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn split_qkvz_roundtrip() {
        let d = QWEN4_35B_A3B_DIMS;
        let rw = 1usize;
        let mut qkvz = vec![0.0f32; (d.qkv_gate_out_rows() as usize) * rw];
        for i in 0..qkvz.len() {
            qkvz[i] = i as f32;
        }
        let (qkv, z) = split_qkvz(
            &qkvz,
            d.qkv_rows() as usize,
            d.qkv_gate_z_rows() as usize,
            rw,
        );
        assert_eq!(qkv.len(), 8192);
        assert_eq!(z.len(), 4096);
        assert_eq!(qkv[0], 0.0);
        assert_eq!(z[0], 8192.0);
        let (q, k, v) = split_qkv(
            &qkv,
            d.q_rows() as usize,
            d.k_rows() as usize,
            d.v_rows() as usize,
            rw,
        );
        assert_eq!(q.len(), 2048);
        assert_eq!(k.len(), 2048);
        assert_eq!(v.len(), 4096);
        assert_eq!(k[0], 2048.0);
        assert_eq!(v[0], 4096.0);
    }

    #[test]
    fn beta_gate_shapes() {
        let beta_raw = vec![0.0, 1.0, -1.0];
        let alpha = vec![0.1, 0.2, 0.3];
        let dt_bias = vec![0.01, 0.02, 0.03];
        let ssm_a = vec![1.0, 1.0, 1.0];
        let (beta, gate) = compute_beta_gate(&beta_raw, &alpha, &dt_bias, &ssm_a);
        assert_eq!(beta.len(), 3);
        assert_eq!(gate.len(), 3);
        assert!((beta[0] - 0.5).abs() < 1e-6);
        assert!(gate[0] > 0.0);
    }
}

/// Mean over HC streams: input [n_embd, hc, T] contiguous by ne0, returns [n_embd, T].
pub fn hc_mean_collapse(x: &[f32], n_embd: usize, hc: usize, t: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_embd * t];
    let inv = 1.0 / hc as f32;
    for tok in 0..t {
        for c in 0..hc {
            let base = tok * hc * n_embd + c * n_embd;
            let dst = tok * n_embd;
            for i in 0..n_embd {
                out[dst + i] += x[base + i];
            }
        }
        let dst = tok * n_embd;
        for i in 0..n_embd {
            out[dst + i] *= inv;
        }
    }
    out
}

/// HC combine (source-grounded): w = 2*sigmoid(inject); out = residual + block_out*w broadcast over hc streams.
/// residual [n_embd,hc,T], block_out [n_embd,T], inject [hc,T] -> [n_embd,hc,T]
pub fn hc_combine(
    residual: &[f32],
    block_out: &[f32],
    inject: &[f32],
    n_embd: usize,
    hc: usize,
    t: usize,
) -> Vec<f32> {
    let mut out = residual.to_vec();
    for tok in 0..t {
        for c in 0..hc {
            let w = 2.0 * sigmoid(inject[tok * hc + c]);
            let src = tok * n_embd;
            let dst = tok * hc * n_embd + c * n_embd;
            for i in 0..n_embd {
                out[dst + i] += block_out[src + i] * w;
            }
        }
    }
    out
}

#[cfg(test)]
mod hc_tests {
    use super::*;
    #[test]
    fn hc_mean_collapse_averages_streams() {
        // n_embd=2,hc=2,t=1 => [s0,s1] where s0=[1,2], s1=[3,4] => mean [2,3]
        let x = vec![1.0, 2.0, 3.0, 4.0];
        let y = hc_mean_collapse(&x, 2, 2, 1);
        assert_eq!(y, vec![2.0, 3.0]);
    }
    #[test]
    fn hc_combine_zero_inject_is_plain_add() {
        // inject very negative => sigmoid~0 => w~0
        let residual = vec![1.0, 2.0, 3.0, 4.0]; // n_embd=2,hc=2,t=1
        let block_out = vec![10.0, 20.0];
        let inject = vec![-1000.0, -1000.0];
        let y = hc_combine(&residual, &block_out, &inject, 2, 2, 1);
        assert!((y[0] - 1.0).abs() < 1e-3);
        assert!((y[1] - 2.0).abs() < 1e-3);
        assert!((y[2] - 3.0).abs() < 1e-3);
        assert!((y[3] - 4.0).abs() < 1e-3);
    }
    #[test]
    fn hc_combine_positive_inject_adds_scaled_block() {
        // inject 0 => sigmoid 0.5 => w=1.0
        let residual = vec![0.0, 0.0, 0.0, 0.0];
        let block_out = vec![1.0, 2.0];
        let inject = vec![0.0, 0.0];
        let y = hc_combine(&residual, &block_out, &inject, 2, 2, 1);
        assert!((y[0] - 1.0).abs() < 1e-6);
        assert!((y[1] - 2.0).abs() < 1e-6);
        assert!((y[2] - 1.0).abs() < 1e-6);
        assert!((y[3] - 2.0).abs() < 1e-6);
    }
}

/// Minimal 1-token GDN recurrent step (no replay, kda=false), source-grounded from ggml gated_delta_net.
/// q,k: [S_v, H_k], v: [S_v, H_v], g: [H_v] (scalar per head), beta: [H_v], state: [S_v*S_v*H_v] (transposed rows).
/// Returns (output[S_v*H_v], new_state same shape).
pub fn gated_delta_net_1tok(
    q: &[f32], k: &[f32], v: &[f32], g: &[f32], beta: &[f32], state: &[f32],
    s_v: usize, h_k: usize, h_v: usize,
) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(q.len(), s_v * h_k);
    assert_eq!(k.len(), s_v * h_k);
    assert_eq!(v.len(), s_v * h_v);
    assert_eq!(g.len(), h_v);
    assert_eq!(beta.len(), h_v);
    assert_eq!(state.len(), s_v * s_v * h_v);
    let scale = 1.0 / (s_v as f32).sqrt();
    let mut out = vec![0.0f32; s_v * h_v];
    let mut st = state.to_vec();
    for hv in 0..h_v {
        let hk = hv % h_k;
        let qh = &q[hk * s_v..(hk + 1) * s_v];
        let kh = &k[hk * s_v..(hk + 1) * s_v];
        let vh = &v[hv * s_v..(hv + 1) * s_v];
        let beta_v = beta[hv];
        let g_v = g[hv].exp();
        let s_base = hv * s_v * s_v;
        // S *= exp(g)
        for i in 0..(s_v * s_v) { st[s_base + i] *= g_v; }
        // delta[j] = (v[j] - dot(S_row_j,k)) * beta
        let mut delta = vec![0.0f32; s_v];
        for j in 0..s_v {
            let row = &st[s_base + j * s_v..s_base + (j + 1) * s_v];
            let mut sum = 0.0f32;
            for i in 0..s_v { sum += row[i] * kh[i]; }
            delta[j] = (vh[j] - sum) * beta_v;
        }
        // S_row_j += k * delta[j]
        for j in 0..s_v {
            let dj = delta[j];
            let row = &mut st[s_base + j * s_v..s_base + (j + 1) * s_v];
            for i in 0..s_v { row[i] += kh[i] * dj; }
        }
        // out[j] = dot(S_row_j,q) * scale
        for j in 0..s_v {
            let row = &st[s_base + j * s_v..s_base + (j + 1) * s_v];
            let mut sum = 0.0f32;
            for i in 0..s_v { sum += row[i] * qh[i]; }
            out[hv * s_v + j] = sum * scale;
        }
    }
    (out, st)
}

fn matvec_auto(w: &[u8], m: usize, n: usize, x: &[f32]) -> Vec<f32> {
    let q8_bytes = (m * n / 32) * 34;
    let bf16_bytes = m * n * 2;
    if w.len() == q8_bytes {
        return crate::kernel::matvec_q8_0(w, m, n, x);
    }
    if w.len() == bf16_bytes {
        let mut out = vec![0.0f32; m];
        for row in 0..m {
            let mut acc = 0.0f32;
            let base = row * n * 2;
            for col in 0..n {
                let bits = u16::from_le_bytes([w[base + col * 2], w[base + col * 2 + 1]]);
                acc += f32::from_bits((bits as u32) << 16) * x[col];
            }
            out[row] = acc;
        }
        return out;
    }
    let wlen = w.len();
    panic!("matvec_auto: unsupported bytes={wlen} for m={m} n={n} (q8={q8_bytes} bf16={bf16_bytes})");
}

/// Minimal 1-token HC mix (no fused op). Returns (mixed[n_embd], inject[hc]).
/// x: residual [n_embd*hc], norm_w [n_embd*hc], down_inject_w: Q8_0/BF16 bytes [260 rows x 8192], up_w: Q8_0/BF16 bytes [256 rows x 8192].
pub fn hc_mix_1tok(
    x: &[f32], norm_w: &[f32], down_inject_w: &[u8], up_w: &[u8],
    n_embd: usize, hc: usize, hc_lr: usize,
) -> (Vec<f32>, Vec<f32>) {
    let hc_dim = n_embd * hc;
    // grouped RMSNorm: per stream then scale by gamma [n_embd,hc]
    let mut xn = vec![0.0f32; hc_dim];
    for c in 0..hc {
        let mut ss = 0.0f32;
        for i in 0..n_embd { let v = x[c*n_embd+i]; ss += v*v; }
        let inv = 1.0 / ((ss / n_embd as f32) + 1e-6).sqrt();
        for i in 0..n_embd {
            let idx = c*n_embd+i;
            xn[idx] = x[idx] * inv * norm_w[idx];
        }
    }
    // down_inject: 260 x 8192
    let di = matvec_auto(down_inject_w, hc_lr + hc, hc_dim, &xn);
    let mut lo = di[..hc_lr].to_vec();
    let mut inject = di[hc_lr..].to_vec();
    let inv_hc = 1.0 / hc as f32;
    for v in lo.iter_mut() { *v *= inv_hc; }
    for v in inject.iter_mut() { *v *= inv_hc; }
    for v in lo.iter_mut() { *v = *v / (1.0 + (-*v).exp()); }
    // up: 8192 x 256? actual GGUF [256,8192] means ne0=256,ne1=8192 => 8192 rows x 256 cols
    let gate = matvec_auto(up_w, hc_dim, hc_lr, &lo);
    let mut gated = vec![0.0f32; hc_dim];
    for i in 0..hc_dim { gated[i] = xn[i] * (1.0/(1.0+(-gate[i]).exp())); }
    let mut mixed = vec![0.0f32; n_embd];
    for c in 0..hc { for i in 0..n_embd { mixed[i] += gated[c*n_embd+i]; } }
    for v in mixed.iter_mut() { *v *= inv_hc; }
    (mixed, inject)
}

/// HC mix for output head (no inject). Returns mixed[n_embd].
pub fn hc_mix_1tok_noinject(
    x: &[f32], norm_w: &[f32], down_w: &[u8], up_w: &[u8],
    n_embd: usize, hc: usize, hc_lr: usize,
) -> Vec<f32> {
    let hc_dim = n_embd * hc;
    let mut xn = vec![0.0f32; hc_dim];
    for c in 0..hc {
        let mut ss = 0.0f32;
        for i in 0..n_embd { let v = x[c*n_embd+i]; ss += v*v; }
        let inv = 1.0 / ((ss / n_embd as f32) + 1e-6).sqrt();
        for i in 0..n_embd { let idx = c*n_embd+i; xn[idx] = x[idx] * inv * norm_w[idx]; }
    }
    let mut lo = matvec_auto(down_w, hc_lr, hc_dim, &xn);
    let inv_hc = 1.0 / hc as f32;
    for v in lo.iter_mut() { *v = (*v * inv_hc) / (1.0 + (-(*v * inv_hc)).exp()); } // scale then silu? wait
    // source: lo = silu(scale(mm(down,xn), 1/hc))
    let gate = matvec_auto(up_w, hc_dim, hc_lr, &lo);
    let mut gated = vec![0.0f32; hc_dim];
    for i in 0..hc_dim { gated[i] = xn[i] * (1.0/(1.0+(-gate[i]).exp())); }
    let mut mixed = vec![0.0f32; n_embd];
    for c in 0..hc { for i in 0..n_embd { mixed[i] += gated[c*n_embd+i]; } }
    for v in mixed.iter_mut() { *v *= inv_hc; }
    mixed
}

/// Neox-style RoPE for one head (n_rot dims rotated, rest unchanged).
/// For mrope text-only, all position components are the same => plain RoPE.
/// sections: [s0,s1,s2,s3] pair counts (sum*2 == n_rot) for mrope; pass None for plain.
pub fn rope_neox_inplace(x: &mut [f32], n_rot: usize, pos: usize, freq_base: f32, sections: Option<&[usize;4]>) {
    let half = n_rot / 2;
    for i in 0..half {
        let freq = 1.0f32 / freq_base.powf((2 * i) as f32 / n_rot as f32);
        let p = if let Some(sec) = sections {
            // mrope: determine which section this pair belongs to
            let mut acc = 0usize;
            let mut psel = pos;
            for (si, &s) in sec.iter().enumerate() {
                if i < acc + s { psel = pos; let _ = si; break; } // text-only: all same
                acc += s;
            }
            psel
        } else { pos } as f32;
        let angle = p * freq;
        let (s, c) = angle.sin_cos();
        let x0 = x[i];
        let x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x1 * c + x0 * s;
    }
}
