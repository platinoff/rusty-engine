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
/// `scale(rms_norm(x, eps/n), 1/sqrt(n))`, applied per contiguous `head_dim` slice
/// (llama.cpp sees `x` as `[head_dim, n_heads, T]`, so `n = ne0 = head_dim`).
pub fn gdn_l2_norm(x: &[f32], eps: f32, head_dim: usize) -> Vec<f32> {
    if head_dim == 0 {
        return Vec::new();
    }
    let n = head_dim as f32;
    let scale = 1.0 / n.sqrt();
    let mut out = Vec::with_capacity(x.len());
    for head in x.chunks_exact(head_dim) {
        let ss = head.iter().map(|v| v * v).sum::<f32>() / n;
        let inv = 1.0 / (ss + eps / n).sqrt();
        out.extend(head.iter().map(|v| v * inv * scale));
    }
    out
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
        let y = gdn_l2_norm(&x, 1e-6, 2);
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
        for (i, slot) in qkvz.iter_mut().enumerate() {
            *slot = i as f32;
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
/// residual `[n_embd,hc,T]`, block_out `[n_embd,T]`, inject `[hc,T]` -> `[n_embd,hc,T]`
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

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    #[test]
    fn hc_mix_rows_matches_1tok_per_row() {
        let n_embd = 4usize;
        let hc = 2usize;
        let hc_lr = 2usize;
        let hc_dim = n_embd * hc;
        let norm_w: Vec<f32> = (0..hc_dim).map(|i| 0.5 + i as f32 * 0.1).collect();
        let down_vals: Vec<f32> = (0..(hc_lr + hc) * hc_dim)
            .map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.1)
            .collect();
        let up_vals: Vec<f32> = (0..hc_dim * hc_lr)
            .map(|i| ((i * 5 % 13) as f32 - 6.0) * 0.05)
            .collect();
        let down_w = bf16_bytes(&down_vals);
        let up_w = bf16_bytes(&up_vals);
        let rows = 3usize;
        let x: Vec<f32> = (0..rows * hc_dim)
            .map(|i| (i as f32 * 0.37).sin())
            .collect();
        let (mixed_all, inject_all) =
            hc_mix_rows(&x, rows, &norm_w, &down_w, &up_w, n_embd, hc, hc_lr);
        for r in 0..rows {
            let (mixed, inject) = hc_mix_1tok(
                &x[r * hc_dim..(r + 1) * hc_dim],
                &norm_w,
                &down_w,
                &up_w,
                n_embd,
                hc,
                hc_lr,
            );
            for i in 0..n_embd {
                assert!(
                    (mixed_all[r * n_embd + i] - mixed[i]).abs() < 1e-5,
                    "row {r} mixed[{i}]"
                );
            }
            for i in 0..hc {
                assert!(
                    (inject_all[r * hc + i] - inject[i]).abs() < 1e-5,
                    "row {r} inject[{i}]"
                );
            }
        }
    }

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
/// q,k: `[S_v, H_k]`, v: `[S_v, H_v]`, g: `[H_v]` (scalar per head), beta: `[H_v]`, state: `[S_v*S_v*H_v]` (transposed rows).
/// Returns (`output[S_v*H_v]`, new_state same shape).
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_net_1tok(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    state: &[f32],
    s_v: usize,
    h_k: usize,
    h_v: usize,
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
        for i in 0..(s_v * s_v) {
            st[s_base + i] *= g_v;
        }
        // delta[j] = (v[j] - dot(S_row_j,k)) * beta
        let mut delta = vec![0.0f32; s_v];
        for j in 0..s_v {
            let row = &st[s_base + j * s_v..s_base + (j + 1) * s_v];
            let mut sum = 0.0f32;
            for i in 0..s_v {
                sum += row[i] * kh[i];
            }
            delta[j] = (vh[j] - sum) * beta_v;
        }
        // S_row_j += k * delta[j]
        for j in 0..s_v {
            let dj = delta[j];
            let row = &mut st[s_base + j * s_v..s_base + (j + 1) * s_v];
            for i in 0..s_v {
                row[i] += kh[i] * dj;
            }
        }
        // out[j] = dot(S_row_j,q) * scale
        for j in 0..s_v {
            let row = &st[s_base + j * s_v..s_base + (j + 1) * s_v];
            let mut sum = 0.0f32;
            for i in 0..s_v {
                sum += row[i] * qh[i];
            }
            out[hv * s_v + j] = sum * scale;
        }
    }
    (out, st)
}

/// Matvec over Q8_0 or BF16 weight bytes (the two dtypes the qwen4 dense path uses).
pub fn matvec_auto(w: &[u8], m: usize, n: usize, x: &[f32]) -> Vec<f32> {
    let q8_bytes = (m * n / 32) * 34;
    let bf16_bytes = m * n * 2;
    if w.len() == q8_bytes {
        return crate::kernel::matvec_q8_0_dispatch(w, m, n, x);
    }
    if w.len() == bf16_bytes {
        let mut out = vec![0.0f32; m];
        for (row, slot) in out.iter_mut().enumerate().take(m) {
            let mut acc = 0.0f32;
            let base = row * n * 2;
            for (col, &mv) in x.iter().take(n).enumerate() {
                let bits = u16::from_le_bytes([w[base + col * 2], w[base + col * 2 + 1]]);
                acc += f32::from_bits((bits as u32) << 16) * mv;
            }
            *slot = acc;
        }
        return out;
    }
    let wlen = w.len();
    panic!(
        "matvec_auto: unsupported bytes={wlen} for m={m} n={n} (q8={q8_bytes} bf16={bf16_bytes})"
    );
}

/// Batched counterpart of [`matvec_auto`]: `W[m×n] · X[rows×n] → Out[rows×m]`.
///
/// Q8_0 weights go through the batched [`crate::kernel::matmul_q8_0_dispatch`], which
/// dequantizes each weight row once per activation tile instead of once per token.
/// BF16 has no batched kernel yet, so it falls back to one [`matvec_auto`] per row.
pub fn matmul_auto(w: &[u8], m: usize, n: usize, x: &[f32], rows: usize) -> Vec<f32> {
    let q8_bytes = (m * n / 32) * 34;
    let bf16_bytes = m * n * 2;
    if w.len() == q8_bytes {
        return crate::kernel::matmul_q8_0_dispatch(w, m, n, x, rows);
    }
    if w.len() == bf16_bytes {
        debug_assert_eq!(x.len(), rows * n, "matmul_auto: X rows × n");
        let mut out = Vec::with_capacity(rows * m);
        for r in 0..rows {
            out.extend(matvec_auto(w, m, n, &x[r * n..(r + 1) * n]));
        }
        return out;
    }
    let wlen = w.len();
    panic!(
        "matmul_auto: unsupported bytes={wlen} for m={m} n={n} rows={rows} (q8={q8_bytes} bf16={bf16_bytes})"
    );
}

/// Minimal 1-token HC mix (no fused op). Returns (`mixed[n_embd]`, `inject[hc]`).
/// x: residual `[n_embd*hc]`, norm_w `[n_embd*hc]`, down_inject_w: Q8_0/BF16 bytes `[260 rows x 8192]`, up_w: Q8_0/BF16 bytes `[256 rows x 8192]`.
pub fn hc_mix_1tok(
    x: &[f32],
    norm_w: &[f32],
    down_inject_w: &[u8],
    up_w: &[u8],
    n_embd: usize,
    hc: usize,
    hc_lr: usize,
) -> (Vec<f32>, Vec<f32>) {
    let hc_dim = n_embd * hc;
    // grouped RMSNorm: per stream then scale by gamma [n_embd,hc]
    let mut xn = vec![0.0f32; hc_dim];
    for c in 0..hc {
        let mut ss = 0.0f32;
        for i in 0..n_embd {
            let v = x[c * n_embd + i];
            ss += v * v;
        }
        let inv = 1.0 / ((ss / n_embd as f32) + 1e-6).sqrt();
        for i in 0..n_embd {
            let idx = c * n_embd + i;
            xn[idx] = x[idx] * inv * norm_w[idx];
        }
    }
    // down_inject: 260 x 8192
    let di = matvec_auto(down_inject_w, hc_lr + hc, hc_dim, &xn);
    let mut lo = di[..hc_lr].to_vec();
    let mut inject = di[hc_lr..].to_vec();
    let inv_hc = 1.0 / hc as f32;
    for v in lo.iter_mut() {
        *v *= inv_hc;
    }
    for v in inject.iter_mut() {
        *v *= inv_hc;
    }
    for v in lo.iter_mut() {
        *v = *v / (1.0 + (-*v).exp());
    }
    // up: 8192 x 256? actual GGUF [256,8192] means ne0=256,ne1=8192 => 8192 rows x 256 cols
    let gate = matvec_auto(up_w, hc_dim, hc_lr, &lo);
    let mut gated = vec![0.0f32; hc_dim];
    for i in 0..hc_dim {
        gated[i] = xn[i] * (1.0 / (1.0 + (-gate[i]).exp()));
    }
    let mut mixed = vec![0.0f32; n_embd];
    for c in 0..hc {
        for i in 0..n_embd {
            mixed[i] += gated[c * n_embd + i];
        }
    }
    for v in mixed.iter_mut() {
        *v *= inv_hc;
    }
    (mixed, inject)
}

/// Batched [`hc_mix_1tok`] over `rows` residuals: returns (`mixed[rows*n_embd]`,
/// `inject[rows*hc]`), row-major. The two dense projections go through
/// [`matmul_auto`] so a prefill pass dequantizes them once for the whole prompt;
/// the per-row norm, sigmoid/silu and stream collapse stay scalar and identical
/// to the 1-token order.
#[allow(clippy::too_many_arguments)]
pub fn hc_mix_rows(
    x: &[f32],
    rows: usize,
    norm_w: &[f32],
    down_inject_w: &[u8],
    up_w: &[u8],
    n_embd: usize,
    hc: usize,
    hc_lr: usize,
) -> (Vec<f32>, Vec<f32>) {
    let hc_dim = n_embd * hc;
    debug_assert_eq!(x.len(), rows * hc_dim, "hc_mix_rows: X rows × hc_dim");
    // grouped RMSNorm: per row, per stream.
    let mut xn = vec![0.0f32; rows * hc_dim];
    for r in 0..rows {
        let xr = &x[r * hc_dim..(r + 1) * hc_dim];
        let xnr = &mut xn[r * hc_dim..(r + 1) * hc_dim];
        for c in 0..hc {
            let mut ss = 0.0f32;
            for i in 0..n_embd {
                let v = xr[c * n_embd + i];
                ss += v * v;
            }
            let inv = 1.0 / ((ss / n_embd as f32) + 1e-6).sqrt();
            for i in 0..n_embd {
                let idx = c * n_embd + i;
                xnr[idx] = xr[idx] * inv * norm_w[idx];
            }
        }
    }
    let di = matmul_auto(down_inject_w, hc_lr + hc, hc_dim, &xn, rows);
    let inv_hc = 1.0 / hc as f32;
    let mut lo_all = vec![0.0f32; rows * hc_lr];
    let mut inject = vec![0.0f32; rows * hc];
    for r in 0..rows {
        for i in 0..hc_lr {
            let v = di[r * (hc_lr + hc) + i] * inv_hc;
            lo_all[r * hc_lr + i] = v / (1.0 + (-v).exp());
        }
        for i in 0..hc {
            inject[r * hc + i] = di[r * (hc_lr + hc) + hc_lr + i] * inv_hc;
        }
    }
    let gate_all = matmul_auto(up_w, hc_dim, hc_lr, &lo_all, rows);
    let mut mixed = vec![0.0f32; rows * n_embd];
    for r in 0..rows {
        let xnr = &xn[r * hc_dim..(r + 1) * hc_dim];
        let gr = &gate_all[r * hc_dim..(r + 1) * hc_dim];
        for c in 0..hc {
            for i in 0..n_embd {
                let idx = c * n_embd + i;
                mixed[r * n_embd + i] += xnr[idx] * (1.0 / (1.0 + (-gr[idx]).exp()));
            }
        }
        for v in mixed[r * n_embd..(r + 1) * n_embd].iter_mut() {
            *v *= inv_hc;
        }
    }
    (mixed, inject)
}

/// HC mix for output head (no inject). Returns `mixed[n_embd]`.
pub fn hc_mix_1tok_noinject(
    x: &[f32],
    norm_w: &[f32],
    down_w: &[u8],
    up_w: &[u8],
    n_embd: usize,
    hc: usize,
    hc_lr: usize,
) -> Vec<f32> {
    let hc_dim = n_embd * hc;
    let mut xn = vec![0.0f32; hc_dim];
    for c in 0..hc {
        let mut ss = 0.0f32;
        for i in 0..n_embd {
            let v = x[c * n_embd + i];
            ss += v * v;
        }
        let inv = 1.0 / ((ss / n_embd as f32) + 1e-6).sqrt();
        for i in 0..n_embd {
            let idx = c * n_embd + i;
            xn[idx] = x[idx] * inv * norm_w[idx];
        }
    }
    let mut lo = matvec_auto(down_w, hc_lr, hc_dim, &xn);
    let inv_hc = 1.0 / hc as f32;
    // source: lo = silu(scale(mm(down, xn), 1/hc))
    for v in lo.iter_mut() {
        let s = *v * inv_hc;
        *v = s / (1.0 + (-s).exp());
    }
    let gate = matvec_auto(up_w, hc_dim, hc_lr, &lo);
    let mut gated = vec![0.0f32; hc_dim];
    for i in 0..hc_dim {
        gated[i] = xn[i] * (1.0 / (1.0 + (-gate[i]).exp()));
    }
    let mut mixed = vec![0.0f32; n_embd];
    for c in 0..hc {
        for i in 0..n_embd {
            mixed[i] += gated[c * n_embd + i];
        }
    }
    for v in mixed.iter_mut() {
        *v *= inv_hc;
    }
    mixed
}

/// Neox-style RoPE for one head (n_rot dims rotated, rest unchanged).
/// For mrope text-only, all position components are the same => plain RoPE.
/// sections: `[s0,s1,s2,s3]` pair counts (sum*2 == n_rot) for mrope; pass None for plain.
pub fn rope_neox_inplace(
    x: &mut [f32],
    n_rot: usize,
    pos: usize,
    freq_base: f32,
    sections: Option<&[usize; 4]>,
) {
    let half = n_rot / 2;
    for i in 0..half {
        let freq = 1.0f32 / freq_base.powf((2 * i) as f32 / n_rot as f32);
        let p = if let Some(sec) = sections {
            // mrope: determine which section this pair belongs to
            let mut acc = 0usize;
            let mut psel = pos;
            for (si, &s) in sec.iter().enumerate() {
                if i < acc + s {
                    psel = pos;
                    let _ = si;
                    break;
                } // text-only: all same
                acc += s;
            }
            psel
        } else {
            pos
        } as f32;
        let angle = p * freq;
        let (s, c) = angle.sin_cos();
        let x0 = x[i];
        let x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x1 * c + x0 * s;
    }
}

// ---------------------------------------------------------------------------
// QSA block selection (full-attention layers).
// ---------------------------------------------------------------------------

/// QSA block selection: visible-cell mask for one full-attention layer.
///
/// `scores[p]` is the indexer score of the completed block `p` (`block` cells
/// per block); the `budget_cells / block` highest-scoring blocks are visible,
/// and the cells of the trailing partial block are always visible (the mask
/// never hides the newest tokens). Short contexts keep every block; equal
/// scores keep block order (stable sort).
pub fn qsa_cell_mask(
    scores: &[f32],
    block: usize,
    budget_cells: usize,
    n_cells: usize,
) -> Vec<bool> {
    let block = block.max(1);
    let mut mask = vec![false; n_cells];
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    order.truncate((budget_cells / block).min(scores.len()));
    for &p in &order {
        for m in 0..block {
            if let Some(cell) = mask.get_mut(p * block + m) {
                *cell = true;
            }
        }
    }
    for m in mask.iter_mut().skip((n_cells / block) * block) {
        *m = true;
    }
    mask
}

/// Compact a visible-cell mask into ascending cell indices.
///
/// The attention path iterates this row list instead of scanning every cell
/// with a boolean mask (upstream llama.cpp PR #33007 direction: "attend to the
/// QSA selection through K/V row lists"). Order is preserved, so the per-cell
/// accumulation order stays identical to the masked scan.
pub fn visible_cells(mask: &[bool]) -> Vec<usize> {
    mask.iter()
        .enumerate()
        .filter(|(_, v)| **v)
        .map(|(i, _)| i)
        .collect()
}

#[cfg(test)]
mod qsa_tests {
    use super::*;

    fn kept(mask: &[bool]) -> Vec<usize> {
        mask.iter()
            .enumerate()
            .filter(|(_, v)| **v)
            .map(|(i, _)| i)
            .collect()
    }

    #[test]
    fn short_context_keeps_every_block() {
        // 2 scored blocks, budget 512 blocks: everything visible.
        let mask = qsa_cell_mask(&[0.1, 0.2], 4, 2048, 8);
        assert_eq!(kept(&mask), (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn budget_caps_the_kept_blocks_by_score() {
        // 3 scored blocks, budget 2 blocks: the two best (blocks 2 and 0).
        let mask = qsa_cell_mask(&[1.0, 0.5, 2.0], 4, 8, 12);
        assert_eq!(kept(&mask), vec![0, 1, 2, 3, 8, 9, 10, 11]);
    }

    #[test]
    fn trailing_partial_block_is_always_visible() {
        // 11 cells: 2 completed blocks + 3 trailing cells, budget 1 block.
        let mask = qsa_cell_mask(&[1.0, 2.0], 4, 4, 11);
        assert_eq!(kept(&mask), vec![4, 5, 6, 7, 8, 9, 10]);
    }

    #[test]
    fn no_scores_keeps_only_the_trailing_cells() {
        let mask = qsa_cell_mask(&[], 4, 2048, 6);
        assert_eq!(kept(&mask), vec![4, 5]);
        assert!(qsa_cell_mask(&[], 4, 2048, 0).is_empty());
    }

    #[test]
    fn equal_scores_keep_block_order() {
        // Stable sort: ties keep the lower block index under the cap.
        let mask = qsa_cell_mask(&[0.0, 0.0, 0.0], 4, 4, 12);
        assert_eq!(kept(&mask), vec![0, 1, 2, 3]);
    }

    #[test]
    fn zero_block_does_not_panic() {
        let mask = qsa_cell_mask(&[1.0], 0, 8, 4);
        assert_eq!(kept(&mask), vec![0], "block 0 behaves as 1");
    }

    #[test]
    fn eight_k_context_keeps_budget_blocks_and_tail() {
        // 8192 completed blocks = 32768 cells (> 8k tokens) + 3 trailing cells.
        let n_blocks = 8192usize;
        let scores: Vec<f32> = (0..n_blocks).map(|i| (i % 97) as f32).collect();
        let n_cells = n_blocks * 4 + 3;
        let mask = qsa_cell_mask(&scores, 4, 2048, n_cells);
        let kept = kept(&mask);
        // budget 2048 cells / 4 = 512 blocks + the 3 trailing cells.
        assert_eq!(kept.len(), 512 * 4 + 3);
        assert!(mask[n_cells - 1], "trailing cells stay visible");
        assert_eq!(mask.len(), n_cells);
    }

    #[test]
    fn visible_cells_is_the_ascending_row_list() {
        assert_eq!(visible_cells(&[true, false, true, true]), vec![0, 2, 3]);
        assert_eq!(visible_cells(&[true, true]), vec![0, 1]);
        assert!(visible_cells(&[false, false]).is_empty());
        assert!(visible_cells(&[]).is_empty());
    }

    #[test]
    fn row_list_matches_the_mask_scan_bitwise() {
        let mask = qsa_cell_mask(&[1.0, 0.5, 2.0, 3.0, 0.1], 4, 8, 22);
        let selected = visible_cells(&mask);
        assert!(!selected.is_empty() && selected.len() < mask.len());
        let n = 22;
        let d = 8;
        let q: Vec<f32> = (0..d).map(|i| (i as f32 * 0.37).sin()).collect();
        let k: Vec<Vec<f32>> = (0..n)
            .map(|t| (0..d).map(|i| ((t * d + i) as f32 * 0.11).cos()).collect())
            .collect();
        let v: Vec<Vec<f32>> = (0..n)
            .map(|t| (0..d).map(|i| ((t * d + i) as f32 * 0.07).sin()).collect())
            .collect();
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        // Old path: full scan with the mask, then a full-length softmax.
        let mut old_scores = Vec::with_capacity(n);
        for t in 0..n {
            old_scores.push(if mask[t] {
                dot(&q, &k[t]) / (d as f32).sqrt()
            } else {
                f32::NEG_INFINITY
            });
        }
        let m = old_scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut old_e: Vec<f32> = old_scores.iter().map(|s| (s - m).exp()).collect();
        let sum: f32 = old_e.iter().sum();
        for e in old_e.iter_mut() {
            *e /= sum;
        }
        let mut old_out = vec![0.0f32; d];
        for i in 0..d {
            for t in 0..n {
                old_out[i] += old_e[t] * v[t][i];
            }
        }
        // New path: row list only.
        let mut new_scores = Vec::with_capacity(selected.len());
        for &t in &selected {
            new_scores.push(dot(&q, &k[t]) / (d as f32).sqrt());
        }
        let m2 = new_scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut new_e: Vec<f32> = new_scores.iter().map(|s| (s - m2).exp()).collect();
        let sum2: f32 = new_e.iter().sum();
        for e in new_e.iter_mut() {
            *e /= sum2;
        }
        let mut new_out = vec![0.0f32; d];
        for (j, &t) in selected.iter().enumerate() {
            for i in 0..d {
                new_out[i] += new_e[j] * v[t][i];
            }
        }
        assert_eq!(
            old_out, new_out,
            "row list must match the mask scan bitwise"
        );
    }
}

// ---------------------------------------------------------------------------
// PLE (per-layer n-gram embedding), qwen4exp `build_ple`.
// ---------------------------------------------------------------------------

/// Grouped RMSNorm over `hc` streams of width `n`: per-stream RMS, then gamma `[n, hc]`.
fn grouped_rms_norm(x: &[f32], w: &[f32], n: usize, hc: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; n * hc];
    for c in 0..hc {
        let mut ss = 0.0f32;
        for i in 0..n {
            let v = x[c * n + i];
            ss += v * v;
        }
        let inv = 1.0 / ((ss / n as f32) + eps).sqrt();
        for i in 0..n {
            let idx = c * n + i;
            out[idx] = x[idx] * inv * w[idx];
        }
    }
    out
}

/// PLE n-gram hash row indices for one token position (`llm_graph_input_qwen4exp_ple::set_input`).
///
/// `prev` is the nearest-first token history (`prev[0]` = one position back). A missing
/// predecessor or an EOS in the window resets the remaining context to EOS; the current
/// token never cuts its own window. Returns `(ngram_size - 1) * heads_per_ngram` row ids
/// (`head h = (n - 2) * heads_per_ngram + g` for each n-gram length `n`).
#[allow(clippy::too_many_arguments)]
pub fn ple_ngram_rows(
    token: u32,
    prev: &[u32],
    ngram_size: usize,
    eos: u32,
    multipliers: &[u64],
    head_offsets: &[usize],
    head_vocab_sizes: &[usize],
    heads_per_ngram: usize,
) -> Vec<i32> {
    let n_heads = ngram_size.saturating_sub(1) * heads_per_ngram;
    if ngram_size == 0 {
        return Vec::new();
    }
    let mut ctx = vec![0u32; ngram_size];
    ctx[0] = token;
    let mut cut = false;
    for (s, slot) in ctx.iter_mut().enumerate().skip(1) {
        let t = if cut { None } else { prev.get(s - 1).copied() };
        cut = cut || t.is_none() || t == Some(eos);
        *slot = if cut { eos } else { t.unwrap_or(eos) };
    }
    let mut rows = vec![0i32; n_heads];
    for n in 2..=ngram_size {
        let mut mixed = (ctx[0] as u64).wrapping_mul(multipliers.first().copied().unwrap_or(1));
        for (j, &tok) in ctx.iter().enumerate().take(n).skip(1) {
            let m = multipliers.get(j).copied().unwrap_or(1);
            mixed ^= (tok as u64).wrapping_mul(m);
        }
        for g in 0..heads_per_ngram {
            let h = (n - 2) * heads_per_ngram + g;
            if h >= n_heads || h >= head_offsets.len() || h >= head_vocab_sizes.len() {
                break;
            }
            rows[h] = (mixed % head_vocab_sizes[h] as u64 + head_offsets[h] as u64) as i32;
        }
    }
    rows
}

/// One-token PLE block (`llama_model_qwen4exp::graph::build_ple`), single sequence.
///
/// - `ple_emb`: `[head_dim * n_heads]` gathered PLE table rows (head-major), already scaled.
/// - `hidden`: wide residual `[n_embd * hc]`.
/// - `ple_key_w` / `ple_value_w`: Q8_0 (or BF16) weight bytes.
/// - `norm_key` / `norm_query` / `norm_conv`: F32 `[n_embd * hc]`.
/// - `conv_w`: F32 `[kernel, n_embd * hc]` (ggml `ne0 = kernel` ⇒ flat `k + kernel * c`).
/// - `conv_hist`: most-recent-first history of previous `normalized` outputs (missing ⇒ 0).
///
/// Returns `(hidden + gated + silu(conv), normalized)`; the caller pushes `normalized`
/// onto the conv history (length `(kernel - 1) * dil`).
#[allow(clippy::too_many_arguments)]
pub fn ple_block_1tok(
    ple_emb: &[f32],
    hidden: &[f32],
    ple_key_w: &[u8],
    ple_value_w: &[u8],
    norm_key: &[f32],
    norm_query: &[f32],
    norm_conv: &[f32],
    conv_w: &[f32],
    conv_hist: &[Vec<f32>],
    n_embd: usize,
    hc: usize,
    kernel: usize,
    dil: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let hc_dim = n_embd * hc;
    let key = grouped_rms_norm(
        &matvec_auto(ple_key_w, hc_dim, n_embd, ple_emb),
        norm_key,
        n_embd,
        hc,
        eps,
    );
    let query = grouped_rms_norm(hidden, norm_query, n_embd, hc, eps);
    let value = matvec_auto(ple_value_w, n_embd, n_embd, ple_emb);

    // per-stream dot product, scaled, then a signed square root before the sigmoid
    let inv_sqrt = 1.0 / (n_embd as f32).sqrt();
    let mut gate = vec![0.0f32; hc];
    for (c, g) in gate.iter_mut().enumerate() {
        let mut s = 0.0f32;
        for i in 0..n_embd {
            s += key[c * n_embd + i] * query[c * n_embd + i];
        }
        s *= inv_sqrt;
        let sgn = if s > 0.0 {
            1.0
        } else if s < 0.0 {
            -1.0
        } else {
            0.0
        };
        let mag = s.abs().max(1e-6).sqrt();
        *g = sigmoid(sgn * mag);
    }

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    let mut gated = vec![0.0f32; hc_dim];
    for c in 0..hc {
        for i in 0..n_embd {
            gated[c * n_embd + i] = value[i] * gate[c];
        }
    }
    let normalized = grouped_rms_norm(&gated, norm_conv, n_embd, hc, eps);

    // depthwise causal conv (dilated), then SiLU
    let mut conv_out = vec![0.0f32; hc_dim];
    for (c, slot) in conv_out.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for k in 0..kernel {
            let j = (kernel - 1 - k) * dil;
            let x = if j == 0 {
                normalized[c]
            } else {
                conv_hist.get(j - 1).map_or(0.0, |v| v[c])
            };
            acc += conv_w[k + kernel * c] * x;
        }
        *slot = acc * sigmoid(acc);
    }

    let mut out = hidden.to_vec();
    for i in 0..hc_dim {
        out[i] += gated[i] + conv_out[i];
    }
    (out, normalized)
}

#[cfg(test)]
mod ple_tests {
    use super::*;
    use crate::quant::quantize_q8_0;

    #[test]
    fn ngram_rows_hand_computed() {
        // ngram=3, per_gram=2, mult [3,5,7], vocab [11,13,17,19], offsets [100,200,300,400].
        let rows = ple_ngram_rows(
            2,
            &[4, 6],
            3,
            999,
            &[3, 5, 7],
            &[100, 200, 300, 400],
            &[11, 13, 17, 19],
            2,
        );
        // n=2: 2*3 ^ 4*5 = 6 ^ 20 = 18 -> 18%11+100, 18%13+200
        // n=3: 18 ^ 6*7 = 18 ^ 42 = 56     -> 56%17+300, 56%19+400
        assert_eq!(rows, vec![107, 205, 305, 418]);
    }

    #[test]
    fn ngram_rows_eos_and_missing_cut() {
        let mult = [3u64, 5, 7];
        let off = [0usize, 0, 0, 0];
        let voc = [1_000_019usize, 1_000_079, 1_000_103, 1_000_121];
        // EOS at one position back cuts the rest of the window: ctx = [2, 999, 999].
        let with_eos = ple_ngram_rows(2, &[999, 6], 3, 999, &mult, &off, &voc, 2);
        // Missing predecessor reads as EOS too.
        let missing = ple_ngram_rows(2, &[], 3, 999, &mult, &off, &voc, 2);
        assert_eq!(with_eos, missing);
        let mixed2 = (2u64 * 3) ^ (999u64 * 5);
        let mixed3 = mixed2 ^ (999u64 * 7);
        assert_eq!(with_eos[0] as u64, mixed2 % 1_000_019);
        assert_eq!(with_eos[2] as u64, mixed3 % 1_000_103);
        // The token itself being EOS does not cut its own context.
        let self_eos = ple_ngram_rows(999, &[4, 6], 3, 999, &mult, &off, &voc, 2);
        let mixed2b = (999u64 * 3) ^ (4u64 * 5);
        assert_eq!(self_eos[0] as u64, mixed2b % 1_000_019);
    }

    #[test]
    fn ple_block_conv_history_and_gate() {
        let n_embd = 32usize; // matvec_q8_0 requires n % 32 == 0
        let hc = 1usize;
        let hc_dim = n_embd * hc;
        // Constant 1.0 weights quantize exactly through Q8_0 (d*q == 1).
        let ones_w = quantize_q8_0(&vec![1.0f32; hc_dim * n_embd]).unwrap();
        let ones = vec![1.0f32; hc_dim];
        let ple_emb = vec![1.0f32; n_embd];
        let hidden = vec![1.0f32; hc_dim];
        // kernel=2, dil=1: conv[k=0] reads history[0], conv[k=1] reads the current value.
        let conv_w = vec![1.0f32; 2 * hc_dim]; // w[0,c]=1, w[1,c]=1
        let hist = vec![vec![2.0f32; hc_dim]];
        let (out, normalized) = ple_block_1tok(
            &ple_emb, &hidden, &ones_w, &ones_w, &ones, &ones, &ones, &conv_w, &hist, n_embd, hc,
            2, 1, 1e-6,
        );
        // value[i] = key[i] = n_embd -> key_n = query_n = 1, s = sqrt(n_embd),
        // gate = sigmoid(sqrt(s)).
        let s = (n_embd as f32) / (n_embd as f32).sqrt();
        let gate = sigmoid(s.sqrt());
        // gated is constant => normalized is all-ones (RMSNorm with gamma 1).
        assert!(normalized.iter().all(|v| (v - 1.0).abs() < 1e-3));
        // conv = 1*hist + 1*normalized = 3 -> silu(3); out = 1 + gated + silu(3).
        let expect = 1.0 + n_embd as f32 * gate + 3.0 * sigmoid(3.0);
        for v in &out {
            assert!((v - expect).abs() < 5e-2, "out={v} expect={expect}");
        }
        // With no history the conv only sees the current value.
        let (out0, _) = ple_block_1tok(
            &ple_emb,
            &hidden,
            &ones_w,
            &ones_w,
            &ones,
            &ones,
            &ones,
            &conv_w,
            &[],
            n_embd,
            hc,
            2,
            1,
            1e-6,
        );
        let expect0 = 1.0 + n_embd as f32 * gate + 1.0 * sigmoid(1.0);
        for v in &out0 {
            assert!((v - expect0).abs() < 5e-2, "out={v} expect={expect0}");
        }
    }
}
