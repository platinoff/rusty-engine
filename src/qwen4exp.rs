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
