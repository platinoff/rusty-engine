//! Routed-expert LoRA sidecar (P4-M2): f32 `A/B` delta around an immutable base.
//!
//! Contract: `docs/gsv/research/QWEN4_MANIPULATION_CONTRACT_M0_2026-12-08.md` (M2).
//! `y = W x + scale * B(A(x))` where `W` is the untouched Q4_K base. No-MTP,
//! no base mutation, no quality claim.

use crate::core::{EngineError, Result};
use crate::qmat::QMat;

fn err(message: impl Into<String>) -> EngineError {
    EngineError {
        message: message.into(),
    }
}

/// Low-rank f32 delta for one routed-expert projection.
///
/// `a` is `rank × in_dim` and `b` is `out_dim × rank`, both row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct LoraDelta {
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub scale: f32,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

impl LoraDelta {
    /// Build a delta, validating the three matrix shapes up front.
    pub fn new(
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        scale: f32,
        a: Vec<f32>,
        b: Vec<f32>,
    ) -> Result<Self> {
        if a.len() != rank * in_dim {
            return Err(err(format!(
                "lora: A must be {rank}x{in_dim} = {}, got {}",
                rank * in_dim,
                a.len()
            )));
        }
        if b.len() != out_dim * rank {
            return Err(err(format!(
                "lora: B must be {out_dim}x{rank} = {}, got {}",
                out_dim * rank,
                b.len()
            )));
        }
        Ok(Self {
            in_dim,
            out_dim,
            rank,
            scale,
            a,
            b,
        })
    }

    /// `scale * B(A x)` in f32, after the base dequant/matmul.
    pub fn delta(&self, x: &[f32]) -> Result<Vec<f32>> {
        if x.len() != self.in_dim {
            return Err(err(format!(
                "lora: x len {} != in_dim {}",
                x.len(),
                self.in_dim
            )));
        }
        let mut mid = vec![0f32; self.rank];
        for (r, m) in mid.iter_mut().enumerate() {
            let row = &self.a[r * self.in_dim..(r + 1) * self.in_dim];
            *m = row.iter().zip(x).map(|(w, v)| w * v).sum();
        }
        let mut out = vec![0f32; self.out_dim];
        for (o, slot) in out.iter_mut().enumerate() {
            let row = &self.b[o * self.rank..(o + 1) * self.rank];
            *slot = self.scale * row.iter().zip(&mid).map(|(w, v)| w * v).sum::<f32>();
        }
        Ok(out)
    }

    /// sha256 of `A` as little-endian f32 bytes (manifest audit).
    pub fn a_sha256(&self) -> String {
        crate::patch::sha256_hex(&f32_bytes(&self.a))
    }

    /// sha256 of `B` as little-endian f32 bytes (manifest audit).
    pub fn b_sha256(&self) -> String {
        crate::patch::sha256_hex(&f32_bytes(&self.b))
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// Sidecar manifest: what the delta attaches to plus hashes for audit/rollback.
#[derive(Clone, Debug, PartialEq)]
pub struct LoraManifest {
    /// sha256 of the immutable base artifact (GGUF/pack).
    pub base_sha256: String,
    /// Target tensor, e.g. `blk.0.ffn_gate_exps.weight`.
    pub tensor: String,
    pub rank: usize,
    pub scale: f32,
    pub a_sha256: String,
    pub b_sha256: String,
    pub layers: Vec<usize>,
    pub experts: Vec<usize>,
}

impl LoraManifest {
    pub fn to_json(&self) -> String {
        serde_json::json!({
            "base_sha256": self.base_sha256,
            "tensor": self.tensor,
            "rank": self.rank,
            "scale": self.scale,
            "a_sha256": self.a_sha256,
            "b_sha256": self.b_sha256,
            "layers": self.layers,
            "experts": self.experts,
        })
        .to_string()
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| err(format!("lora: manifest is not valid JSON: {e}")))?;
        let get_str = |key: &str| -> Result<String> {
            v.get(key)
                .and_then(|x| x.as_str())
                .map(str::to_owned)
                .ok_or_else(|| err(format!("lora: manifest missing string `{key}`")))
        };
        let get_u64 = |key: &str| -> Result<u64> {
            v.get(key)
                .and_then(|x| x.as_u64())
                .ok_or_else(|| err(format!("lora: manifest missing integer `{key}`")))
        };
        let get_usize_vec = |key: &str| -> Result<Vec<usize>> {
            v.get(key)
                .and_then(|x| x.as_array())
                .ok_or_else(|| err(format!("lora: manifest missing array `{key}`")))?
                .iter()
                .map(|x| {
                    x.as_u64()
                        .map(|n| n as usize)
                        .ok_or_else(|| err(format!("lora: `{key}` must hold integers")))
                })
                .collect()
        };
        let base_sha256 = get_str("base_sha256")?;
        let tensor = get_str("tensor")?;
        let a_sha256 = get_str("a_sha256")?;
        let b_sha256 = get_str("b_sha256")?;
        let rank = get_u64("rank")? as usize;
        let scale =
            v.get("scale")
                .and_then(|x| x.as_f64())
                .ok_or_else(|| err("lora: manifest missing number `scale`"))? as f32;
        if tensor.is_empty() {
            return Err(err("lora: manifest tensor must not be empty"));
        }
        if rank == 0 {
            return Err(err("lora: manifest rank must be > 0"));
        }
        for (name, hash) in [
            ("base_sha256", &base_sha256),
            ("a_sha256", &a_sha256),
            ("b_sha256", &b_sha256),
        ] {
            if !is_sha256_hex(hash) {
                return Err(err(format!("lora: manifest `{name}` must be 64 hex chars")));
            }
        }
        Ok(Self {
            base_sha256,
            tensor,
            rank,
            scale,
            a_sha256,
            b_sha256,
            layers: get_usize_vec("layers")?,
            experts: get_usize_vec("experts")?,
        })
    }
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// One base projection plus an optional sidecar delta, base left untouched.
pub fn matvec_with_sidecar(base: &QMat, x: &[f32], delta: Option<&LoraDelta>) -> Result<Vec<f32>> {
    if x.len() != base.cols() {
        return Err(err(format!(
            "lora: x len {} != base cols {}",
            x.len(),
            base.cols()
        )));
    }
    let y = base.matvec(x);
    let Some(d) = delta else {
        return Ok(y);
    };
    if d.in_dim != base.cols() || d.out_dim != base.rows() {
        return Err(err(format!(
            "lora: delta {}x{} does not fit base {}x{}",
            d.out_dim,
            d.in_dim,
            base.rows(),
            base.cols()
        )));
    }
    let dy = d.delta(x)?;
    Ok(y.iter().zip(dy).map(|(o, d)| o + d).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// in 3, out 2, rank 2: A = [[1,0,-1],[0.5,2,0]], B = [[1,0],[0,1]], scale 0.25.
    fn delta_2x3() -> LoraDelta {
        LoraDelta::new(
            3,
            2,
            2,
            0.25,
            vec![1.0, 0.0, -1.0, 0.5, 2.0, 0.0],
            vec![1.0, 0.0, 0.0, 1.0],
        )
        .unwrap()
    }

    #[test]
    fn delta_matches_explicit_low_rank_product() {
        let d = delta_2x3();
        // A x = [-2, 4.5]; B (A x) = [-2, 4.5]; * 0.25 = [-0.5, 1.125].
        assert_eq!(d.delta(&[1.0, 2.0, 3.0]).unwrap(), vec![-0.5, 1.125]);
    }

    #[test]
    fn rank_zero_delta_is_zero() {
        let d = LoraDelta::new(4, 2, 0, 3.0, vec![], vec![]).unwrap();
        assert_eq!(d.delta(&[1.0, 2.0, 3.0, 4.0]).unwrap(), vec![0.0, 0.0]);
    }

    #[test]
    fn shape_mismatch_fails_loud() {
        assert!(LoraDelta::new(3, 2, 2, 1.0, vec![1.0], vec![1.0]).is_err());
        assert!(delta_2x3().delta(&[1.0, 2.0]).is_err());
    }

    #[test]
    fn matvec_with_sidecar_adds_delta_and_keeps_base() {
        // 2x3 base; rows [1,0,0] and [0,1,0].
        let base = QMat::from_f32(vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0], 2, 3);
        let x = vec![1.0, 2.0, 3.0];
        let before = base.matvec(&x);
        let y = matvec_with_sidecar(&base, &x, Some(&delta_2x3())).unwrap();
        assert_eq!(base.matvec(&x), before, "base must stay immutable");
        assert_eq!(y, vec![before[0] - 0.5, before[1] + 1.125]);
    }

    #[test]
    fn sidecar_rejects_dim_mismatch() {
        let base = QMat::from_f32(vec![1.0; 6], 2, 3);
        let d = LoraDelta::new(2, 2, 1, 1.0, vec![1.0, 1.0], vec![1.0, 1.0]).unwrap();
        assert!(matvec_with_sidecar(&base, &[1.0, 2.0, 3.0], Some(&d)).is_err());
        assert!(matvec_with_sidecar(&base, &[1.0, 2.0], None).is_err());
    }

    #[test]
    fn manifest_json_roundtrip() {
        let m = LoraManifest {
            base_sha256: "a".repeat(64),
            tensor: "blk.0.ffn_gate_exps.weight".into(),
            rank: 2,
            scale: 0.25,
            a_sha256: "b".repeat(64),
            b_sha256: "c".repeat(64),
            layers: vec![0],
            experts: vec![1, 3],
        };
        assert_eq!(LoraManifest::from_json(&m.to_json()).unwrap(), m);
    }

    #[test]
    fn manifest_rejects_missing_or_bad_fields() {
        assert!(LoraManifest::from_json("{}").is_err());
        let bad = r#"{"base_sha256":"x","tensor":"t","rank":2,"scale":1.0,"a_sha256":"a","b_sha256":"b","layers":[],"experts":[]}"#;
        assert!(LoraManifest::from_json(bad).is_err());
    }

    #[test]
    fn hashes_track_the_weights() {
        let d1 = delta_2x3();
        let mut d2 = delta_2x3();
        assert_eq!(d1.a_sha256(), d2.a_sha256());
        d2.a[0] += 1.0;
        assert_ne!(d1.a_sha256(), d2.a_sha256());
    }
}
