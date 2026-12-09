//! Qwen4Exp (Qwen4-35B-A3B GGUF arch `qwen4exp`) structural contract.
//! Source-grounded: vendored llama.cpp b12969 qwen4exp.cpp + local GGUF metadata evidence.
//! No MTP. No compute/oracle parity claim.

/// Full-attn interval pattern: `[T,T,T,F]` repeated 10x (40 layers).
pub const BLOCK_COUNT: usize = 40;
pub const FULL_ATTN_INTERVAL: usize = 4; // every 4th is full-attn in pattern terms

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4ExpLayerKind {
    /// Recurrent linear-attn / GDN path.
    Recurrent,
    /// Full attention path (QSA/indexer capable in llama.cpp).
    FullAttn,
}

pub fn layer_kind(layer: usize) -> Qwen4ExpLayerKind {
    // Metadata pattern [T,T,T,F]x10 => layers 3,7,11,...,39 are full-attn.
    if (layer + 1) % FULL_ATTN_INTERVAL == 0 {
        Qwen4ExpLayerKind::FullAttn
    } else {
        Qwen4ExpLayerKind::Recurrent
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4ExpDims {
    pub embd: u32,
    pub inner: u32,
    pub state: u32,
    pub groups: u32,
    pub dt_rank: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub key_len: u32,
    pub val_len: u32,
    pub conv_kernel: u32,
    pub hc: u32,
    pub hc_lr: u32,
    pub experts: u32,
    pub experts_used: u32,
    pub ffn: u32,
}

/// Qwen4-35B-A3B Q4_K_M GGUF metadata (local evidence 2026-12-08).
pub const QWEN4_35B_A3B_DIMS: Qwen4ExpDims = Qwen4ExpDims {
    embd: 2048,
    inner: 4096,
    state: 128,
    groups: 16,
    dt_rank: 32,
    heads: 16,
    kv_heads: 2,
    key_len: 256,
    val_len: 256,
    conv_kernel: 4,
    hc: 4,
    hc_lr: 256,
    experts: 256,
    experts_used: 8,
    ffn: 512,
};

impl Qwen4ExpDims {
    /// z gate rows in fused qkv_gate output: [qkv_mixed | z].
    pub const fn qkv_gate_z_rows(&self) -> u32 {
        self.state * self.dt_rank
    }
    pub const fn q_rows(&self) -> u32 {
        self.state * self.groups
    }
    pub const fn k_rows(&self) -> u32 {
        self.state * self.groups
    }
    pub const fn v_rows(&self) -> u32 {
        self.state * self.dt_rank
    }
    pub const fn qkv_rows(&self) -> u32 {
        self.q_rows() + self.k_rows() + self.v_rows()
    }
    pub const fn qkv_gate_out_rows(&self) -> u32 {
        self.qkv_rows() + self.qkv_gate_z_rows()
    }
    pub const fn conv_channels(&self) -> u32 {
        self.qkv_rows()
    }
    pub const fn beta_alpha_rows(&self) -> u32 {
        self.dt_rank * 2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_pattern_matches_tttf_x10() {
        let kinds: Vec<Qwen4ExpLayerKind> = (0..BLOCK_COUNT).map(layer_kind).collect();
        assert_eq!(kinds[0], Qwen4ExpLayerKind::Recurrent);
        assert_eq!(kinds[1], Qwen4ExpLayerKind::Recurrent);
        assert_eq!(kinds[2], Qwen4ExpLayerKind::Recurrent);
        assert_eq!(kinds[3], Qwen4ExpLayerKind::FullAttn);
        assert_eq!(kinds[39], Qwen4ExpLayerKind::FullAttn);
        let full = kinds
            .iter()
            .filter(|k| **k == Qwen4ExpLayerKind::FullAttn)
            .count();
        assert_eq!(full, 10);
    }

    #[test]
    fn split_sizes_match_source_grounded_contract() {
        let d = QWEN4_35B_A3B_DIMS;
        assert_eq!(d.q_rows(), 2048);
        assert_eq!(d.k_rows(), 2048);
        assert_eq!(d.v_rows(), 4096);
        assert_eq!(d.qkv_gate_z_rows(), 4096);
        assert_eq!(d.qkv_rows(), 8192);
        assert_eq!(d.qkv_gate_out_rows(), 12288);
        assert_eq!(d.conv_channels(), 8192);
        assert_eq!(d.beta_alpha_rows(), 64);
        assert_eq!(d.v_rows(), d.inner);
    }
}

pub fn tn_blk(layer: usize, suffix: &str) -> String {
    format!("blk.{layer}.{suffix}")
}

// Recurrent (GDN/SSM) layer tensors
pub fn tn_attn_qkv_gate(layer: usize) -> String {
    tn_blk(layer, "attn_qkv_gate.weight")
}
pub fn tn_ssm_conv1d(layer: usize) -> String {
    tn_blk(layer, "ssm_conv1d.weight")
}
pub fn tn_ssm_dt_bias(layer: usize) -> String {
    tn_blk(layer, "ssm_dt.bias")
}
pub fn tn_ssm_a(layer: usize) -> String {
    tn_blk(layer, "ssm_a")
}
pub fn tn_ssm_beta_alpha(layer: usize) -> String {
    tn_blk(layer, "ssm_beta_alpha.weight")
}
pub fn tn_ssm_norm(layer: usize) -> String {
    tn_blk(layer, "ssm_norm.weight")
}
pub fn tn_ssm_out(layer: usize) -> String {
    tn_blk(layer, "ssm_out.weight")
}

// Full-attn layer tensors
pub fn tn_attn_q(layer: usize) -> String {
    tn_blk(layer, "attn_q.weight")
}
pub fn tn_attn_k(layer: usize) -> String {
    tn_blk(layer, "attn_k.weight")
}
pub fn tn_attn_v(layer: usize) -> String {
    tn_blk(layer, "attn_v.weight")
}
pub fn tn_attn_output(layer: usize) -> String {
    tn_blk(layer, "attn_output.weight")
}
pub fn tn_attn_q_norm(layer: usize) -> String {
    tn_blk(layer, "attn_q_norm.weight")
}
pub fn tn_attn_k_norm(layer: usize) -> String {
    tn_blk(layer, "attn_k_norm.weight")
}

// HC (hyper-connections) tensors
pub fn tn_hc_attn_norm(layer: usize) -> String {
    tn_blk(layer, "hc_attn_norm.weight")
}
pub fn tn_hc_attn_up(layer: usize) -> String {
    tn_blk(layer, "hc_attn_up.weight")
}
pub fn tn_hc_attn_down_inject(layer: usize) -> String {
    tn_blk(layer, "hc_attn_down_inject.weight")
}
pub fn tn_hc_ffn_norm(layer: usize) -> String {
    tn_blk(layer, "hc_ffn_norm.weight")
}
pub fn tn_hc_ffn_up(layer: usize) -> String {
    tn_blk(layer, "hc_ffn_up.weight")
}
pub fn tn_hc_ffn_down_inject(layer: usize) -> String {
    tn_blk(layer, "hc_ffn_down_inject.weight")
}

// Routed MoE + shared expert tensors
pub fn tn_ffn_gate_inp(layer: usize) -> String {
    tn_blk(layer, "ffn_gate_inp.weight")
}
pub fn tn_ffn_gate_exps(layer: usize) -> String {
    tn_blk(layer, "ffn_gate_exps.weight")
}
pub fn tn_ffn_up_exps(layer: usize) -> String {
    tn_blk(layer, "ffn_up_exps.weight")
}
pub fn tn_ffn_down_exps(layer: usize) -> String {
    tn_blk(layer, "ffn_down_exps.weight")
}
pub fn tn_ffn_gate_inp_shexp(layer: usize) -> String {
    tn_blk(layer, "ffn_gate_inp_shexp.weight")
}
pub fn tn_ffn_gate_shexp(layer: usize) -> String {
    tn_blk(layer, "ffn_gate_shexp.weight")
}
pub fn tn_ffn_up_shexp(layer: usize) -> String {
    tn_blk(layer, "ffn_up_shexp.weight")
}
pub fn tn_ffn_down_shexp(layer: usize) -> String {
    tn_blk(layer, "ffn_down_shexp.weight")
}

// PLE tensors
pub fn tn_indexer_q_proj(layer: usize) -> String {
    tn_blk(layer, "indexer.q_proj.weight")
}

pub fn tn_indexer_k_proj(layer: usize) -> String {
    tn_blk(layer, "indexer.k_proj.weight")
}

pub fn tn_indexer_q_norm(layer: usize) -> String {
    tn_blk(layer, "indexer.q_norm.weight")
}

pub fn tn_indexer_k_norm(layer: usize) -> String {
    tn_blk(layer, "indexer.k_norm.weight")
}

pub fn tn_ple_key(layer: usize) -> String {
    tn_blk(layer, "ple_key.weight")
}
pub fn tn_ple_value(layer: usize) -> String {
    tn_blk(layer, "ple_value.weight")
}
pub fn tn_ple_conv1d(layer: usize) -> String {
    tn_blk(layer, "ple_conv1d.weight")
}
pub fn tn_ple_norm_key(layer: usize) -> String {
    tn_blk(layer, "ple_norm_key.weight")
}
pub fn tn_ple_norm_query(layer: usize) -> String {
    tn_blk(layer, "ple_norm_query.weight")
}
pub fn tn_ple_norm_conv(layer: usize) -> String {
    tn_blk(layer, "ple_norm_conv.weight")
}

pub const TN_TOKEN_EMBD: &str = "token_embd.weight";
pub const TN_OUTPUT: &str = "output.weight";
pub const TN_PER_LAYER_TOKEN_EMBD: &str = "per_layer_token_embd.weight";
// qwen4exp uses HC head mix (not plain output_norm).
pub const TN_OUTPUT_HC_NORM: &str = "output_hc_norm.weight";
pub const TN_OUTPUT_HC_DOWN: &str = "output_hc_down.weight";
pub const TN_OUTPUT_HC_UP: &str = "output_hc_up.weight";

#[cfg(test)]
mod name_tests {
    use super::*;
    #[test]
    fn tensor_names_match_gguf_inventory() {
        assert_eq!(tn_attn_qkv_gate(0), "blk.0.attn_qkv_gate.weight");
        assert_eq!(tn_ssm_conv1d(0), "blk.0.ssm_conv1d.weight");
        assert_eq!(
            tn_hc_attn_down_inject(0),
            "blk.0.hc_attn_down_inject.weight"
        );
        assert_eq!(tn_ffn_down_exps(39), "blk.39.ffn_down_exps.weight");
        assert_eq!(tn_attn_q(3), "blk.3.attn_q.weight");
        assert_eq!(TN_PER_LAYER_TOKEN_EMBD, "per_layer_token_embd.weight");
    }
}

/// Required tensor names for one qwen4exp layer (streaming loader prep).
/// Includes HC/FFN/MoE+shexp and layer-kind-specific attn tensors.
pub fn required_layer_tensor_names(layer: usize, kind: Qwen4ExpLayerKind) -> Vec<String> {
    let mut v = vec![
        tn_hc_attn_norm(layer),
        tn_hc_attn_up(layer),
        tn_hc_attn_down_inject(layer),
        tn_hc_ffn_norm(layer),
        tn_hc_ffn_up(layer),
        tn_hc_ffn_down_inject(layer),
        tn_ffn_gate_inp(layer),
        tn_ffn_gate_exps(layer),
        tn_ffn_up_exps(layer),
        tn_ffn_down_exps(layer),
        tn_ffn_gate_inp_shexp(layer),
        tn_ffn_gate_shexp(layer),
        tn_ffn_up_shexp(layer),
        tn_ffn_down_shexp(layer),
        tn_ple_key(layer),
        tn_ple_value(layer),
        tn_ple_conv1d(layer),
        tn_ple_norm_key(layer),
        tn_ple_norm_query(layer),
        tn_ple_norm_conv(layer),
    ];
    match kind {
        Qwen4ExpLayerKind::Recurrent => {
            v.extend([
                tn_attn_qkv_gate(layer),
                tn_ssm_conv1d(layer),
                tn_ssm_dt_bias(layer),
                tn_ssm_a(layer),
                tn_ssm_beta_alpha(layer),
                tn_ssm_norm(layer),
                tn_ssm_out(layer),
            ]);
        }
        Qwen4ExpLayerKind::FullAttn => {
            v.extend([
                tn_attn_q(layer),
                tn_attn_k(layer),
                tn_attn_v(layer),
                tn_attn_output(layer),
                tn_attn_q_norm(layer),
                tn_attn_k_norm(layer),
            ]);
        }
    }
    v
}

pub fn required_global_tensor_names() -> Vec<String> {
    vec![
        TN_TOKEN_EMBD.into(),
        TN_OUTPUT.into(),
        TN_PER_LAYER_TOKEN_EMBD.into(),
        TN_OUTPUT_HC_NORM.into(),
        TN_OUTPUT_HC_DOWN.into(),
        TN_OUTPUT_HC_UP.into(),
    ]
}

#[cfg(test)]
mod plan_tests {
    use super::*;
    #[test]
    fn layer_plan_has_expected_counts() {
        let r = required_layer_tensor_names(0, Qwen4ExpLayerKind::Recurrent);
        let f = required_layer_tensor_names(3, Qwen4ExpLayerKind::FullAttn);
        assert!(r.iter().any(|n| n == "blk.0.attn_qkv_gate.weight"));
        assert!(r.iter().any(|n| n == "blk.0.ssm_out.weight"));
        assert!(!r.iter().any(|n| n.contains("attn_q.weight")));
        assert!(f.iter().any(|n| n == "blk.3.attn_q.weight"));
        assert!(!f.iter().any(|n| n.contains("ssm_conv1d")));
        assert_eq!(required_global_tensor_names().len(), 6);
    }
}
