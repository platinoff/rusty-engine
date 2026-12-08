//! Qwen4Exp (Qwen4-35B-A3B GGUF arch `qwen4exp`) structural contract.
//! Source-grounded: vendored llama.cpp b12969 qwen4exp.cpp + local GGUF metadata evidence.
//! No MTP. No compute/oracle parity claim.

/// Full-attn interval pattern: [T,T,T,F] repeated 10x (40 layers).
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
    if (layer + 1).is_multiple_of(FULL_ATTN_INTERVAL) {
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
