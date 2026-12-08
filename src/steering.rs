//! Activation steering hooks (P4-M1). No-MTP, no weight mutation.
//! Reversible runtime manipulation: add scaled vector to hidden state.

#[derive(Clone, Debug, PartialEq)]
pub enum SteeringKind {
    /// Add alpha*vector to hidden residual/state.
    Add,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SteeringHook {
    pub layer: usize,
    pub kind: SteeringKind,
    pub alpha: f32,
    pub vector: Vec<f32>,
}

impl SteeringHook {
    pub fn add(layer: usize, alpha: f32, vector: Vec<f32>) -> Self {
        Self {
            layer,
            kind: SteeringKind::Add,
            alpha,
            vector,
        }
    }

    /// Apply hook in place. No-op when dimensions mismatch.
    pub fn apply(&self, layer: usize, hidden: &mut [f32]) -> bool {
        if self.layer != layer || self.vector.len() != hidden.len() {
            return false;
        }
        match self.kind {
            SteeringKind::Add => {
                for (h, v) in hidden.iter_mut().zip(self.vector.iter()) {
                    *h += self.alpha * *v;
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steering_add_applies_on_matching_layer() {
        let hook = SteeringHook::add(2, 0.5, vec![1.0, -2.0, 3.0]);
        let mut h = vec![10.0, 10.0, 10.0];
        assert!(hook.apply(2, &mut h));
        assert_eq!(h, vec![10.5, 9.0, 11.5]);
    }

    #[test]
    fn steering_noop_on_layer_or_dim_mismatch() {
        let hook = SteeringHook::add(2, 1.0, vec![1.0, 2.0]);
        let mut h = vec![0.0, 0.0];
        assert!(!hook.apply(1, &mut h));
        assert_eq!(h, vec![0.0, 0.0]);
        let mut h2 = vec![0.0, 0.0, 0.0];
        assert!(!hook.apply(2, &mut h2));
        assert_eq!(h2, vec![0.0, 0.0, 0.0]);
    }
}
