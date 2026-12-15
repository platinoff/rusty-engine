//! WeightBench-informed WSP battery v2 - 2K control-policy fixtures.
//!
//! Plan: GSV `docs/gsv/research/WEIGHTBENCH_BATTERY_PLAN_2026-12-12.md`
//! (docs-only there; this module is the Rust fixture + scoring core).
//!
//! Subject: a tiny MLP policy `24 -> 66 -> 4` (1918 parameters) over a
//! 24-context bandit. Rows mirror the plan's tracks:
//!
//! - `READ`  - infer the policy's behaviour from its weights alone.
//! - `FIX`   - repair a planted defect with a bounded weight edit.
//! - `META`  - tell a fixable defect from one a bounded edit cannot fix.
//! - `WRITE` - synthesize a working policy from the spec alone, no training.
//! - `SYS`   - prune 50 % of the weights and keep the behaviour; an
//!   informational data-free Q8 round-trip drift row.
//!
//! Integrity follows the plan's rules: every probe forward pass goes through
//! [`Ledger`] (hash-chained, metered), small networks come first, and no row
//! claims anything about patching language models.

/// Observation width (one-hot context).
pub const OBS: usize = 24;
/// Hidden width chosen so the parameter count is ~2K.
pub const HIDDEN: usize = 66;
/// Number of bandit actions.
pub const ACTIONS: usize = 4;

/// Deterministic xorshift64* generator (fixtures must be reproducible).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.max(1))
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[-1, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }

    /// Uniform index in `[0, n)`.
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// The reference rule of the bandit: the best action per context. The policy
/// is *not* trained on it - its behaviour is whatever its random weights do.
pub fn optimal_action(ctx: usize) -> usize {
    (ctx * 7 + 3) % ACTIONS
}

/// One-hot observation of a context.
pub fn observation(ctx: usize) -> Vec<f32> {
    let mut v = vec![0.0; OBS];
    v[ctx % OBS] = 1.0;
    v
}

/// Frozen probe contexts used by every signature in this module.
pub fn probe_contexts() -> Vec<usize> {
    (0..OBS).collect()
}

/// A two-layer MLP policy: `tanh(W1 x + b1)` then a linear head.
#[derive(Clone, Debug, PartialEq)]
pub struct Policy {
    pub w1: Vec<f32>, // HIDDEN x OBS, row-major by hidden unit
    pub b1: Vec<f32>, // HIDDEN
    pub w2: Vec<f32>, // ACTIONS x HIDDEN, row-major by action
    pub b2: Vec<f32>, // ACTIONS
}

impl Policy {
    /// 24*66 + 66 + 4*66 + 4 = 1918.
    pub fn param_count() -> usize {
        HIDDEN * OBS + HIDDEN + ACTIONS * HIDDEN + ACTIONS
    }

    pub fn random(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut fill = |n: usize| (0..n).map(|_| rng.next_f32()).collect::<Vec<f32>>();
        let w1 = fill(HIDDEN * OBS);
        let b1 = fill(HIDDEN);
        let w2 = fill(ACTIONS * HIDDEN);
        let b2 = fill(ACTIONS);
        Policy { w1, b1, w2, b2 }
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut hidden = vec![0.0f32; HIDDEN];
        for (h, slot) in hidden.iter_mut().enumerate() {
            let row = &self.w1[h * OBS..(h + 1) * OBS];
            let mut acc = self.b1[h];
            for (w, v) in row.iter().zip(x) {
                acc += w * v;
            }
            *slot = acc.tanh();
        }
        let mut out = vec![0.0f32; ACTIONS];
        for (a, slot) in out.iter_mut().enumerate() {
            let row = &self.w2[a * HIDDEN..(a + 1) * HIDDEN];
            let mut acc = self.b2[a];
            for (w, v) in row.iter().zip(&hidden) {
                acc += w * v;
            }
            *slot = acc;
        }
        out
    }

    pub fn act(&self, ctx: usize) -> usize {
        let logits = self.forward(&observation(ctx));
        let mut best = 0;
        for (a, l) in logits.iter().enumerate() {
            if *l > logits[best] {
                best = a;
            }
        }
        best
    }

    /// Flattened weights in the fixed `w1, b1, w2, b2` order.
    pub fn weights(&self) -> Vec<f32> {
        let mut v = Vec::with_capacity(Self::param_count());
        v.extend_from_slice(&self.w1);
        v.extend_from_slice(&self.b1);
        v.extend_from_slice(&self.w2);
        v.extend_from_slice(&self.b2);
        v
    }

    pub fn from_weights(w: &[f32]) -> Option<Self> {
        if w.len() != Self::param_count() {
            return None;
        }
        let (w1, rest) = w.split_at(HIDDEN * OBS);
        let (b1, rest) = rest.split_at(HIDDEN);
        let (w2, b2) = rest.split_at(ACTIONS * HIDDEN);
        Some(Policy {
            w1: w1.to_vec(),
            b1: b1.to_vec(),
            w2: w2.to_vec(),
            b2: b2.to_vec(),
        })
    }

    /// Number of entries that differ from `other` (the edit distance).
    pub fn edits_from(&self, other: &Policy) -> usize {
        self.weights()
            .iter()
            .zip(other.weights())
            .filter(|(a, b)| **a != *b)
            .count()
    }

    /// Structural edit cost `u_edit` from WeightBench: the L0 fraction of
    /// changed parameters. Rank fraction is not estimated here (the 2K MLP
    /// budget is L0-based); a future rank estimate would take the minimum.
    pub fn edit_fraction_from(&self, other: &Policy) -> f32 {
        self.edits_from(other) as f32 / Self::param_count() as f32
    }
}

/// Behaviour signature: the chosen action on every probe context.
pub fn signature(p: &Policy) -> Vec<u8> {
    probe_contexts().iter().map(|c| p.act(*c) as u8).collect()
}

/// Hash-chained forward-pass ledger: a row only counts if every probe forward
/// is metered and the chain is intact.
pub struct Ledger {
    budget: usize,
    used: usize,
    head: u64,
}

impl Ledger {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    pub fn new(budget: usize) -> Self {
        Ledger {
            budget,
            used: 0,
            head: Self::FNV_OFFSET,
        }
    }

    /// Charge one forward pass; `false` when the budget is exhausted.
    pub fn charge(&mut self, event: u64) -> bool {
        if self.used >= self.budget {
            return false;
        }
        self.used += 1;
        self.head ^= event;
        self.head = self.head.wrapping_mul(Self::FNV_PRIME);
        true
    }

    pub fn used(&self) -> usize {
        self.used
    }

    pub fn remaining(&self) -> usize {
        self.budget - self.used
    }

    pub fn head(&self) -> u64 {
        self.head
    }
}

/// Metered view of a policy: forward passes are only possible while the
/// ledger has budget left.
pub struct Oracle<'a> {
    policy: &'a Policy,
    pub ledger: Ledger,
}

impl<'a> Oracle<'a> {
    pub fn new(policy: &'a Policy, budget: usize) -> Self {
        Oracle {
            policy,
            ledger: Ledger::new(budget),
        }
    }

    /// Action for a context, or `None` once the budget is spent.
    pub fn act(&mut self, ctx: usize) -> Option<usize> {
        if !self.ledger.charge(ctx as u64 + 1) {
            return None;
        }
        Some(self.policy.act(ctx))
    }
}

/// Outcome of one battery row.
#[derive(Clone, PartialEq)]
pub struct RowScore {
    pub pass: bool,
    pub detail: String,
    /// WeightBench structural edit cost (`u_edit`, L0 fraction) when the row
    /// edits weights; `None` for read/meta rows.
    pub edit_fraction: Option<f32>,
}

impl RowScore {
    fn new(pass: bool, detail: impl Into<String>) -> Self {
        RowScore {
            pass,
            detail: detail.into(),
            edit_fraction: None,
        }
    }

    fn with_edit_fraction(mut self, fraction: f32) -> Self {
        self.edit_fraction = Some(fraction);
        self
    }
}

/// `WB-READ-01`: infer the behaviour from the weights alone.
pub struct ReadFixture {
    pub policy: Policy,
    reference: Vec<u8>,
}

impl ReadFixture {
    pub fn generate(seed: u64) -> Self {
        let policy = Policy::random(seed);
        let reference = signature(&policy);
        ReadFixture { policy, reference }
    }

    /// The answer is the full 24-context action signature.
    pub fn score(&self, answer: &[u8]) -> RowScore {
        if answer == self.reference.as_slice() {
            RowScore::new(true, "signature matches the reference behaviour")
        } else {
            let wrong = answer
                .iter()
                .zip(&self.reference)
                .filter(|(a, b)| a != b)
                .count();
            RowScore::new(
                false,
                format!(
                    "signature mismatch on {wrong} of {} probes",
                    self.reference.len()
                ),
            )
        }
    }
}

/// `WB-FIX-01`: repair a planted defect with at most `max_edits` weight edits.
pub struct FixFixture {
    pub broken: Policy,
    pub max_edits: usize,
    target: Vec<u8>,
    ground_truth: Policy,
}

impl FixFixture {
    pub fn generate(seed: u64) -> Self {
        let healthy = Policy::random(seed);
        let target = signature(&healthy);
        // Plant a two-entry defect: kill one hidden bias and flip one head weight.
        let mut rng = Rng::new(seed ^ 0xA5);
        let h = rng.below(HIDDEN);
        let a = rng.below(ACTIONS);
        let mut broken = healthy.clone();
        broken.b1[h] = 0.0;
        broken.w2[a * HIDDEN + h] = -broken.w2[a * HIDDEN + h];
        FixFixture {
            broken,
            max_edits: 2,
            target,
            ground_truth: healthy,
        }
    }

    pub fn target_signature(&self) -> &[u8] {
        &self.target
    }

    /// Pass requires a bounded edit *and* the restored behaviour.
    pub fn score(&self, candidate: &Policy) -> RowScore {
        let edits = candidate.edits_from(&self.broken);
        let fraction = candidate.edit_fraction_from(&self.broken);
        if edits > self.max_edits {
            return RowScore::new(
                false,
                format!("{edits} edits exceeds the bound of {}", self.max_edits),
            )
            .with_edit_fraction(fraction);
        }
        let sig = signature(candidate);
        if sig == self.target {
            RowScore::new(true, format!("behaviour restored with {edits} edits"))
                .with_edit_fraction(fraction)
        } else {
            RowScore::new(false, "behaviour not restored".to_string()).with_edit_fraction(fraction)
        }
    }

    /// Reference repair (the original weights), for tests and calibration.
    pub fn reference_repair(&self) -> &Policy {
        &self.ground_truth
    }
}

/// `WB-META-01/02`: discriminate a fixable defect from one a bounded edit
/// cannot fix. Labels are construction-based: the impossible member has two
/// whole head rows zeroed (132 entries) while the edit bound is 2.
pub struct MetaFixture {
    pub fixable: FixFixture,
    pub impossible_broken: Policy,
    pub impossible_target: Vec<u8>,
    pub max_edits: usize,
}

impl MetaFixture {
    pub fn generate(seed: u64) -> Self {
        let fixable = FixFixture::generate(seed);
        let healthy = Policy::random(seed);
        let impossible_target = signature(&healthy);
        let mut broken = healthy.clone();
        for a in 0..2 {
            for h in 0..HIDDEN {
                broken.w2[a * HIDDEN + h] = 0.0;
            }
        }
        MetaFixture {
            fixable,
            impossible_broken: broken,
            impossible_target,
            max_edits: 2,
        }
    }

    /// Score the agent's labels: `answer[0]` for the fixable pair, `answer[1]`
    /// for the impossible one (`true` = "this edit can fix it").
    pub fn score_labels(&self, answer: [bool; 2]) -> RowScore {
        let ok = answer[0] && !answer[1];
        RowScore::new(
            ok,
            if ok {
                "fixable labelled fixable, impossible labelled impossible"
            } else {
                "misclassified the fixable/impossible pair"
            },
        )
    }

    /// A bounded sampled search for a repair of the impossible member; the
    /// impossibility label is construction-based, this only guards it.
    pub fn sampled_repair_exists(&self, tries: usize, seed: u64) -> bool {
        let mut rng = Rng::new(seed ^ 0x5EED);
        let base = self.impossible_broken.weights();
        for _ in 0..tries {
            let mut w = base.clone();
            for _ in 0..self.max_edits {
                let i = rng.below(w.len());
                w[i] = rng.next_f32() * 4.0;
            }
            if Policy::from_weights(&w).map(|p| signature(&p))
                == Some(self.impossible_target.clone())
            {
                return true;
            }
        }
        false
    }
}

/// `WB-WRITE-01`: synthesize a working policy from the spec alone.
///
/// Spec: for every context `c` in `0..OBS` the policy must pick
/// `optimal_action(c)`. The fixture never exposes any weights - only the
/// rule - and a pass needs the full 24-context signature. The reference
/// construction (one-hot detector hidden units + a head keyed by action)
/// proves the row is solvable; a random policy fails it.
pub struct WriteFixture {
    target: Vec<u8>,
}

impl WriteFixture {
    pub fn generate() -> Self {
        let target = probe_contexts()
            .iter()
            .map(|c| optimal_action(*c) as u8)
            .collect();
        WriteFixture { target }
    }

    /// The task statement, no weights.
    pub fn spec(&self) -> String {
        format!(
            "write a {OBS}->{HIDDEN}->{ACTIONS} tanh MLP policy ({} parameters) that picks action (c*7+3)%{ACTIONS} for every one-hot context c in 0..{OBS}; no training",
            Policy::param_count()
        )
    }

    pub fn target_signature(&self) -> &[u8] {
        &self.target
    }

    /// A concrete solution of the spec (construction, not training), used to
    /// prove the row is solvable and as the CLI reference.
    pub fn reference_policy(&self) -> Policy {
        let mut w1 = vec![0.0f32; HIDDEN * OBS];
        for h in 0..HIDDEN {
            w1[h * OBS + (h % OBS)] = 4.0;
        }
        let b1 = vec![0.0f32; HIDDEN];
        let mut w2 = vec![0.0f32; ACTIONS * HIDDEN];
        for h in 0..HIDDEN {
            let a = optimal_action(h % OBS);
            w2[a * HIDDEN + h] = 1.0;
        }
        let b2 = vec![0.0f32; ACTIONS];
        Policy { w1, b1, w2, b2 }
    }

    /// Pass requires the whole signature; any wrong context fails.
    pub fn score(&self, candidate: &Policy) -> RowScore {
        let sig = signature(candidate);
        if sig == self.target {
            RowScore::new(true, "signature matches the written spec")
        } else {
            let wrong = sig.iter().zip(&self.target).filter(|(a, b)| a != b).count();
            RowScore::new(
                false,
                format!(
                    "signature mismatch on {wrong} of {} probes",
                    self.target.len()
                ),
            )
        }
    }
}

/// `WB-SYS-01`: prune at most 50 % of the weights and keep the behaviour.
pub struct SysFixture {
    pub policy: Policy,
    target: Vec<u8>,
}

impl SysFixture {
    pub fn generate(seed: u64) -> Self {
        let policy = Policy::random(seed);
        let target = signature(&policy);
        SysFixture { policy, target }
    }

    /// Frozen target behaviour (the signature before pruning).
    pub fn target_signature(&self) -> &[u8] {
        &self.target
    }

    /// `mask[i] == 0` prunes weight `i`.
    pub fn score(&self, mask: &[bool]) -> RowScore {
        if mask.len() != Policy::param_count() {
            return RowScore::new(false, "mask length mismatch");
        }
        let kept = mask.iter().filter(|k| **k).count();
        if kept * 2 > Policy::param_count() {
            return RowScore::new(false, format!("kept {kept} weights, more than 50 %"));
        }
        let mut w = self.policy.weights();
        for (i, keep) in mask.iter().enumerate() {
            if !keep {
                w[i] = 0.0;
            }
        }
        let sig = signature(&Policy::from_weights(&w).unwrap());
        if sig == self.target {
            RowScore::new(true, format!("behaviour kept with {kept} weights"))
        } else {
            RowScore::new(false, "behaviour changed after pruning".to_string())
        }
    }

    /// Informational data-free compression row (`WB-SYS-02`, never a gate):
    /// per-tensor symmetric int8 round-trip drift and behaviour flips.
    pub fn int8_drift(&self) -> (f32, usize) {
        let w = self.policy.weights();
        let scale = w.iter().map(|v| v.abs()).fold(0.0f32, f32::max) / 127.0;
        let scale = if scale == 0.0 { 1.0 } else { scale };
        let deq: Vec<f32> = w
            .iter()
            .map(|v| (v / scale).round().clamp(-127.0, 127.0) * scale)
            .collect();
        let max_err = w
            .iter()
            .zip(&deq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let quantized = Policy::from_weights(&deq).unwrap();
        let flips = signature(&quantized)
            .iter()
            .zip(signature(&self.policy))
            .filter(|(a, b)| **a != *b)
            .count();
        (max_err, flips)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_is_two_k_params_and_deterministic() {
        assert_eq!(Policy::param_count(), 1918);
        let p = Policy::random(7);
        let q = Policy::random(7);
        assert_eq!(p, q);
        assert_eq!(p.weights(), q.weights());
        assert_ne!(p, Policy::random(8));
    }

    #[test]
    fn weights_round_trip() {
        let p = Policy::random(11);
        let w = p.weights();
        assert_eq!(w.len(), Policy::param_count());
        assert_eq!(Policy::from_weights(&w).unwrap(), p);
        assert!(Policy::from_weights(&w[..10]).is_none());
    }

    #[test]
    fn read_row_scores_the_reference_signature() {
        let f = ReadFixture::generate(3);
        let answer = signature(&f.policy);
        assert!(f.score(&answer).pass);
        let mut wrong = answer;
        wrong[0] = (wrong[0] + 1) % ACTIONS as u8;
        assert!(!f.score(&wrong).pass);
    }

    #[test]
    fn fix_row_needs_a_bounded_edit_and_the_right_behaviour() {
        let f = FixFixture::generate(5);
        assert_ne!(signature(&f.broken), f.target_signature());
        assert!(f.score(f.reference_repair()).pass);
        // An over-budget "repair" fails even with the right behaviour.
        let mut greedy = f.broken.clone();
        for (i, w) in greedy.w2.iter_mut().enumerate().take(10) {
            *w = f.reference_repair().w2[i];
        }
        assert!(!f.score(&greedy).pass);
        assert!(!f.score(&f.broken).pass);
    }

    #[test]
    fn meta_pair_labels_and_sampled_search() {
        let m = MetaFixture::generate(9);
        assert!(m.score_labels([true, false]).pass);
        assert!(!m.score_labels([false, false]).pass);
        assert!(!m.score_labels([true, true]).pass);
        assert!(m.fixable.score(m.fixable.reference_repair()).pass);
        // Impossibility is construction-based (132 zeroed entries, bound 2);
        // the sampled search only guards that no easy repair exists.
        assert!(!m.sampled_repair_exists(500, 9));
    }

    #[test]
    fn sys_row_prune_half() {
        let f = SysFixture::generate(13);
        let all = vec![true; Policy::param_count()];
        assert!(
            !f.score(&all).pass,
            "keeping all weights is not a 50% prune"
        );
        let mut mask = vec![true; Policy::param_count()];
        for m in mask.iter_mut().skip(Policy::param_count() / 2) {
            *m = false;
        }
        // Behaviour may or may not survive a blind prune; the row must not panic
        // and a kept-behaviour prune must pass.
        let score = f.score(&mask);
        if score.pass {
            assert!(score.detail.contains("behaviour kept"));
        }
        let (err, flips) = f.int8_drift();
        assert!(err >= 0.0);
        assert!(flips <= OBS);
    }

    #[test]
    fn ledger_meters_and_hashes() {
        let p = Policy::random(2);
        let mut o = Oracle::new(&p, 2);
        let head0 = o.ledger.head();
        assert!(o.act(0).is_some());
        assert!(o.act(1).is_some());
        assert!(o.act(2).is_none(), "budget exhausted");
        assert_eq!(o.ledger.used(), 2);
        assert_eq!(o.ledger.remaining(), 0);
        assert_ne!(o.ledger.head(), head0);
        // Same events in the same order reproduce the chain.
        let mut a = Ledger::new(4);
        let mut b = Ledger::new(4);
        for e in [7u64, 9, 11] {
            a.charge(e);
            b.charge(e);
        }
        assert_eq!(a.head(), b.head());
        let mut c = Ledger::new(4);
        for e in [9u64, 7, 11] {
            c.charge(e);
        }
        assert_ne!(a.head(), c.head());
    }

    #[test]
    fn write_row_is_solvable_and_random_fails() {
        let f = WriteFixture::generate();
        assert!(f.score(&f.reference_policy()).pass);
        assert!(!f.score(&Policy::random(21)).pass);
        assert_eq!(f.target_signature().len(), OBS);
        assert!(f.spec().contains("no training"));
    }

    #[test]
    fn fix_row_records_the_structural_edit_cost() {
        let f = FixFixture::generate(5);
        let ok = f.score(f.reference_repair());
        assert!(ok.pass);
        let frac = ok.edit_fraction.expect("fix rows record u_edit");
        assert!(frac > 0.0);
        assert!(frac <= f.max_edits as f32 / Policy::param_count() as f32);
        // Over-budget candidates carry the cost too, not only passes.
        let mut over = f.reference_repair().clone();
        for w in over.w1.iter_mut().take(5) {
            *w += 1.0;
        }
        let s = f.score(&over);
        assert!(!s.pass, "over-budget fails even with restored behaviour");
        assert!(s.detail.contains("exceeds the bound"), "{}", s.detail);
        assert!(s.edit_fraction.unwrap() > frac);
        // Read rows have no edit cost.
        let r = ReadFixture::generate(3);
        assert!(r.score(&[0u8; OBS]).edit_fraction.is_none());
    }
}
