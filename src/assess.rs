//! Incremental operational assessment (TC-008B §5, §12; TC-008C §2) on RustedDuck's dependency graph.
//!
//! Factor model. Observations become a source factor D[key] whose natural-number weight is the number of slots whose demand
//! lies in that key; the policy is a source factor A[key] = |members(key)|, the number of admissible operating states: STATE is
//! eliminated before the join (Σ_state D[key]·A[key, state] = D[key]·Σ_state A[key, state], since D does not depend on STATE),
//! so J = D ⋈ A holds one row per key instead of one per (key, admissible state). The state-level membership stays
//! reconstructible from the key map (`membership`). The total is T = project(J, []). An observation change is a pair of row edits on
//! D (weight − 1 at the old key, + 1 at the new); RustedDuck's `apply_rows` recomputes only the nodes the edit reaches, keeps
//! unchanged values shared and stops where an output is equal. A key not yet covered by A changes an applicability condition:
//! its row is added in the same update. Missing, duplicate or out-of-range evidence yields `Unknown`.
//!
//! Exactness of the slot elimination: the total is Σ_slot |members(key(slot))| = Σ_key n_key·|members(key)|, and the
//! membership of one slot is members(key(slot)), reconstructed from the key map (`membership`); summing slots of equal key with
//! natural weights loses nothing that a decision reads.
//!
//! Observational quotient. Every condition of the two-site policy is, after the case split east > local·a and west > local·b,
//! a comparison x <= t with x in {east, west, east + west} and t an integer threshold from the policy parameters and the state
//! (`TwoSite::quotient`). Equal side of every threshold => equal truth of every condition for every state => equal complete
//! membership. The key of a demand pair is its threshold cell (three binary searches). The membership bitmap of a cell is
//! evaluated without visiting states: for each threshold kind j a table B_j[k] = {states s : rank(t_j(s)) >= k} answers
//! "x <= t_j(s)" for all states at once (x lies in bucket k: x <= t iff rank(t) >= k), and the policy becomes a formula over
//! twelve 128-bit words. Without a certificate (overflow, more than 128 states, or `certify = false`) the exact key
//! (east, west) and direct evaluation per state are used: same results, no reuse.
use rustedduck::dependency::{DependencyBuilder, DependencyGraph, FactorRowEdit, NodeId};
use rustedduck::Factor;
use std::collections::BTreeMap;

const KEY: u32 = 0;
const WORK: usize = 50_000_000;

/// Two-site capacity policy of the published decision-equivalence workload: state (a, b, c, d) = units of four kinds,
/// demand (east, west); shared capacity shared_c·c + shared_d·d, survivor capacity min(shared_c·c, shared_d·d), local cover
/// `local` per a (east) and b (west), each site at most `site_max`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoSite { pub local: u64, pub shared_c: u64, pub shared_d: u64, pub site_max: u64 }

impl Default for TwoSite { fn default() -> Self { Self { local: 100, shared_c: 80, shared_d: 60, site_max: 160 } } }

/// Threshold kinds per state: (coordinate 0 = east, 1 = west, 2 = east + west).
const KINDS: [usize; 9] = [0, 1, 0, 1, 2, 2, 0, 1, 2]; // A, B, S(e), S(w), S+B, S+A, V+A, V+B, V+A+B

impl TwoSite {
    pub fn admissible(&self, s: &[u64; 4], e: u64, w: u64) -> bool {
        let [a, b, c, d] = *s;
        let (shared, survivor) = (self.shared_c * c + self.shared_d * d, (self.shared_c * c).min(self.shared_d * d));
        let (re, rw) = (e.saturating_sub(self.local * a), w.saturating_sub(self.local * b));
        e <= self.site_max && w <= self.site_max && e + rw <= shared && w + re <= shared && re + rw <= survivor
    }

    /// The nine thresholds of one state in `KINDS` order, None on overflow.
    fn thresholds(&self, &[a, b, c, d]: &[u64; 4]) -> Option<[u64; 9]> {
        let (sa, sb) = (self.local.checked_mul(a)?, self.local.checked_mul(b)?);
        let (sc, sd) = (self.shared_c.checked_mul(c)?, self.shared_d.checked_mul(d)?);
        let (s, v) = (sc.checked_add(sd)?, sc.min(sd));
        Some([sa, sb, s, s, s.checked_add(sb)?, s.checked_add(sa)?, v.checked_add(sa)?, v.checked_add(sb)?, v.checked_add(sa)?.checked_add(sb)?])
    }

    /// Certificate of the observational quotient. With A = local·a, B = local·b, S = shared, V = survivor:
    /// east <= site_max, west <= site_max; east + rw <= S is east <= S (west <= B) or east + west <= S + B (west > B);
    /// west + re <= S is west <= S (east <= A) or east + west <= S + A (east > A); re + rw <= V is east <= V + A (only east
    /// above A), west <= V + B (only west above B), east + west <= V + A + B (both), true (neither). None if a threshold
    /// overflows or there are more than 128 states (bitmap width).
    pub fn quotient(&self, states: &[[u64; 4]]) -> Option<Quotient> {
        if states.len() > 128 { return None; }
        let per: Vec<[u64; 9]> = states.iter().map(|s| self.thresholds(s)).collect::<Option<_>>()?;
        let mut lists: [Vec<u64>; 3] = [vec![self.site_max], vec![self.site_max], vec![]];
        for t in &per { for (j, &x) in t.iter().enumerate() { lists[KINDS[j]].push(x); } }
        for l in &mut lists { l.sort_unstable(); l.dedup(); }
        // B_j[k] = states whose threshold of kind j has rank >= k in its coordinate's list
        let tables: Vec<Vec<u128>> = (0..9).map(|j| {
            let l = &lists[KINDS[j]];
            (0..=l.len()).map(|k| per.iter().enumerate().filter(|(_, t)| l.partition_point(|&y| y < t[j]) >= k).fold(0u128, |b, (i, _)| b | 1 << i)).collect()
        }).collect();
        let site = [lists[0].partition_point(|&y| y < self.site_max), lists[1].partition_point(|&y| y < self.site_max)];
        let all = if states.len() == 128 { u128::MAX } else { (1u128 << states.len()) - 1 };
        let contract = format!("two-site local={} shared_c={} shared_d={} site_max={} states={}", self.local, self.shared_c, self.shared_d, self.site_max,
            blake3::hash(format!("{states:?}").as_bytes()).to_hex());
        Some(Quotient { lists, tables, site, all, contract })
    }
}

/// Threshold cells of the demand plane with membership tables; equal cell => equal admissibility for every state.
#[derive(Clone, Debug)]
pub struct Quotient { lists: [Vec<u64>; 3], tables: Vec<Vec<u128>>, site: [usize; 2], all: u128, pub contract: String }

impl Quotient {
    fn buckets(&self, e: u64, w: u64) -> [usize; 3] {
        let k = |l: &[u64], x: u64| l.partition_point(|&y| y < x);
        [k(&self.lists[0], e), k(&self.lists[1], w), k(&self.lists[2], e + w)]
    }
    /// The cell of (east, west): the number of thresholds below each coordinate, which fixes every comparison x <= t.
    pub fn class(&self, e: u64, w: u64) -> u64 {
        let [ke, kw, ks] = self.buckets(e, w);
        ((ke * (self.lists[1].len() + 1) + kw) * (self.lists[2].len() + 1) + ks) as u64
    }
    pub fn cells(&self) -> u64 { self.lists.iter().map(|l| l.len() as u64 + 1).product() }
    /// Membership bitmap of a cell from the tables: twelve word operations, no state visited.
    pub fn members(&self, e: u64, w: u64) -> u128 {
        let k = self.buckets(e, w);
        let t = |j: usize| self.tables[j][k[KINDS[j]]];
        if k[0] > self.site[0] || k[1] > self.site[1] { return 0; }
        let (ea, wb) = (t(0), t(1)); // east <= A, west <= B
        let c3 = (wb & t(2)) | (!wb & t(4));
        let c4 = (ea & t(3)) | (!ea & t(5));
        let c5 = (ea & wb) | (!ea & wb & t(6)) | (ea & !wb & t(7)) | (!ea & !wb & t(8));
        c3 & c4 & c5 & self.all
    }
    /// Bytes held by the certificate (threshold lists and tables).
    pub fn bytes(&self) -> usize { self.lists.iter().map(|l| l.len() * 8).sum::<usize>() + self.tables.iter().map(|t| t.len() * 16).sum::<usize>() }
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct Report {
    pub changed_slots: usize,
    /// Changed slots whose key (certified: membership class) did not change: no graph edit, no comparison.
    pub same_cell_slots: usize,
    pub admissible_before: u128,
    pub admissible_after: u128,
    pub changed_memberships: usize,
    /// A new decision is required iff some membership changed.
    pub decision_required: bool,
    pub new_keys: usize,
    /// Per-state policy evaluations (0 on the certified path: memberships come from the tables).
    pub policy_evaluations: usize,
    pub row_edits: usize,
    pub recomputed_nodes: usize,
    pub unchanged_results: usize,
    pub shared_values: usize,
    pub work_units: usize,
}

#[derive(Debug, PartialEq)]
pub enum Verdict { Assessed(Report), Unknown(String) }

pub struct Assessment {
    g: DependencyGraph,
    d: NodeId,
    a: NodeId,
    j: NodeId,
    total: NodeId,
    obs: BTreeMap<u64, (u64, u64)>,
    key: BTreeMap<u64, u64>,
    /// Membership bitmap per key (bit i = state i admissible).
    members: BTreeMap<u64, u128>,
    weight: BTreeMap<u64, u128>,
    /// Certified path: canonical key = interned membership bitmap (minimal quotient: equal key iff equal membership).
    canon: BTreeMap<u128, u64>,
    states: Vec<[u64; 4]>,
    policy: TwoSite,
    pub quotient: Option<Quotient>,
    max_demand: u64,
    /// Per-state policy evaluations spent while building.
    pub build_evaluations: usize,
}

impl Assessment {
    /// `certify`: use the observational quotient if its certificate can be built; else (or false) the exact key.
    pub fn new(states: Vec<[u64; 4]>, policy: TwoSite, obs: &[(u64, u64, u64)], max_demand: u64, certify: bool) -> Result<Self, String> {
        let quotient = if certify { policy.quotient(&states) } else { None };
        Self::with_quotient(states, policy, obs, max_demand, quotient)
    }

    /// Like `new` with a prebuilt certificate: it depends only on (states, policy), so many assessments share one build.
    /// The caller guarantees `quotient` was built by `policy.quotient(&states)` (None = exact key).
    pub fn with_quotient(states: Vec<[u64; 4]>, policy: TwoSite, obs: &[(u64, u64, u64)], max_demand: u64, quotient: Option<Quotient>) -> Result<Self, String> {
        if states.len() > 128 { return Err("more than 128 states".into()); }
        let obs: BTreeMap<u64, (u64, u64)> = obs.iter().map(|&(s, e, w)| (s, (e, w))).collect();
        if obs.values().any(|&(e, w)| e > max_demand || w > max_demand) { return Err("observation out of range".into()); }
        let mut key = BTreeMap::new();
        let mut weight: BTreeMap<u64, u128> = BTreeMap::new();
        let mut members = BTreeMap::new();
        let mut evals = 0;
        let mut canon: BTreeMap<u128, u64> = BTreeMap::new();
        for (&s, &(e, w)) in &obs {
            let k = match &quotient {
                Some(q) => { let bits = q.members(e, w); let n = canon.len() as u64; let k = *canon.entry(bits).or_insert(n); members.insert(k, bits); k }
                None => { let k = e * (max_demand + 1) + w; if !members.contains_key(&k) { let (bits, n) = Self::eval(&None, &states, &policy, e, w); members.insert(k, bits); evals += n; } k }
            };
            key.insert(s, k);
            *weight.entry(k).or_default() += 1;
        }
        let mut b = DependencyBuilder::new(WORK);
        let d = b.source(Factor::new(vec![KEY], weight.iter().map(|(&k, &n)| (vec![k], n))).map_err(|e| format!("{e:?}"))?).map_err(|e| format!("{e:?}"))?;
        let a = b.source(Factor::new(vec![KEY], members.iter().filter(|x| *x.1 != 0).map(|(&k, &bits)| (vec![k], bits.count_ones() as u128))).map_err(|e| format!("{e:?}"))?).map_err(|e| format!("{e:?}"))?;
        let j = b.join(d, a).map_err(|e| format!("{e:?}"))?;
        let total = b.project(j, &[]).map_err(|e| format!("{e:?}"))?;
        Ok(Self { g: b.finish(), d, a, j, total, obs, key, members, weight, canon, states, policy, quotient, max_demand, build_evaluations: evals })
    }

    /// Key of (e, w) and the per-state evaluations spent (0 on the certified path, where a new key is registered here).
    fn key_for(&mut self, e: u64, w: u64) -> (u64, usize) {
        match &self.quotient {
            Some(q) => { let bits = q.members(e, w); let n = self.canon.len() as u64; let k = *self.canon.entry(bits).or_insert(n); self.members.entry(k).or_insert(bits); (k, 0) }
            None => {
                let k = e * (self.max_demand + 1) + w;
                if self.members.contains_key(&k) { return (k, 0); }
                let (bits, n) = Self::eval(&None, &self.states, &self.policy, e, w);
                self.members.insert(k, bits);
                (k, n)
            }
        }
    }

    /// Membership bitmap of (e, w) and the number of per-state evaluations it cost (0 with a certificate).
    fn eval(q: &Option<Quotient>, states: &[[u64; 4]], p: &TwoSite, e: u64, w: u64) -> (u128, usize) {
        match q {
            Some(q) => (q.members(e, w), 0),
            None => (states.iter().enumerate().filter(|(_, s)| p.admissible(s, e, w)).fold(0u128, |b, (i, _)| b | 1 << i), states.len()),
        }
    }

    pub fn count(&self) -> u128 { self.g.value(self.total).map(|v| v.rows().values().sum()).unwrap_or(0) }

    /// Complete membership of one slot (bit i = state i admissible), reconstructed from its key.
    pub fn membership(&self, slot: u64) -> Option<u128> { self.members.get(self.key.get(&slot)?).copied() }

    /// Rows held by the observation, policy and join factors, and the number of distinct keys.
    pub fn rows_held(&self) -> [usize; 3] { [self.d, self.a, self.j].map(|n| self.g.value(n).map(|v| v.rows().len()).unwrap_or(0)) }

    /// Applies observation changes (slot, east, west). Unknown slots, duplicate slots or out-of-range values: `Unknown`,
    /// nothing changes.
    pub fn observe(&mut self, changes: &[(u64, u64, u64)]) -> Verdict {
        let mut seen = std::collections::BTreeSet::new();
        for &(s, e, w) in changes {
            if !self.obs.contains_key(&s) { return Verdict::Unknown(format!("no prior observation for slot {s}")); }
            if e > self.max_demand || w > self.max_demand { return Verdict::Unknown(format!("slot {s}: demand outside the evidenced range")); }
            if !seen.insert(s) { return Verdict::Unknown(format!("slot {s}: two observations in one update")); }
        }
        let before = self.count();
        let mut r = Report { admissible_before: before, admissible_after: before, ..Default::default() };
        let mut delta: BTreeMap<u64, i128> = BTreeMap::new();
        let mut a_edits = vec![];
        for &(s, e, w) in changes {
            if self.obs[&s] == (e, w) { continue; }
            r.changed_slots += 1;
            self.obs.insert(s, (e, w));
            let known = self.members.len();
            let old = self.key[&s];
            let (new, n) = self.key_for(e, w);
            r.policy_evaluations += n;
            if old == new { r.same_cell_slots += 1; continue; }
            if self.members.len() > known {
                r.new_keys += 1;
                let n = self.members[&new].count_ones() as u128;
                if n != 0 { a_edits.push(FactorRowEdit { source: self.a, coordinate: vec![new], expected: 0, replacement: n }); }
            }
            r.changed_memberships += (self.members[&old] ^ self.members[&new]).count_ones() as usize;
            self.key.insert(s, new);
            *delta.entry(old).or_default() -= 1;
            *delta.entry(new).or_default() += 1;
        }
        // one edit per key with a net weight change: slots moving between the same keys collapse
        let mut edits: Vec<FactorRowEdit> = delta.into_iter().filter(|x| x.1 != 0).map(|(k, dl)| {
            let w = self.weight.get(&k).copied().unwrap_or(0);
            let n = (w as i128 + dl) as u128;
            if n == 0 { self.weight.remove(&k); } else { self.weight.insert(k, n); }
            FactorRowEdit { source: self.d, coordinate: vec![k], expected: w, replacement: n }
        }).collect();
        edits.extend(a_edits);
        r.row_edits = edits.len();
        r.decision_required = r.changed_memberships > 0;
        if edits.is_empty() { return Verdict::Assessed(r); }
        let (next, st) = match self.g.apply_rows(edits, WORK) { Ok(x) => x, Err(e) => return Verdict::Unknown(format!("update rejected: {e:?}")) };
        (r.recomputed_nodes, r.unchanged_results, r.shared_values, r.work_units) = (st.recomputed_nodes, st.unchanged_results, st.shared_values, st.work_units);
        self.g = next;
        r.admissible_after = self.count();
        Verdict::Assessed(r)
    }
}

/// All states (a, b, c, d) with each count in 0..=max.
pub fn grid(max: u64) -> Vec<[u64; 4]> {
    let n = max + 1;
    (0..n.pow(4)).map(|i| [i / n.pow(3) % n, i / n.pow(2) % n, i / n % n, i % n]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn direct(p: &TwoSite, states: &[[u64; 4]], e: u64, w: u64) -> u128 {
        states.iter().enumerate().filter(|(_, s)| p.admissible(s, e, w)).fold(0u128, |b, (i, _)| b | 1 << i)
    }
    #[test]
    fn certificate_is_sound_and_tables_reproduce_every_membership() {
        // exhaustive beyond the largest threshold: equal cell => equal membership, and the tables give exactly that membership
        for p in [TwoSite::default(), TwoSite { local: 70, shared_c: 90, shared_d: 50, site_max: 150 }] {
            let states = grid(2);
            let q = p.quotient(&states).unwrap();
            let mut seen: BTreeMap<u64, u128> = BTreeMap::new();
            for e in 0..=600 { for w in 0..=600 {
                let bits = direct(&p, &states, e, w);
                assert_eq!(q.members(e, w), bits, "{p:?} ({e},{w})");
                assert_eq!(*seen.entry(q.class(e, w)).or_insert(bits), bits, "cell of ({e},{w})");
            } }
            assert!(seen.len() as u64 <= q.cells());
            let classes: std::collections::BTreeSet<u128> = seen.values().copied().collect();
            eprintln!("{p:?}: cells used {} of {}, distinct memberships (minimal quotient) {}", seen.len(), q.cells(), classes.len());
        }
    }
    #[test]
    fn quotient_and_exact_agree_slot_by_slot() {
        let (p, states) = (TwoSite::default(), grid(2));
        let obs = [(1, 60, 60), (2, 140, 60), (3, 60, 140), (4, 60, 60)];
        let mut q = Assessment::new(states.clone(), p, &obs, 10_000, true).unwrap();
        let mut x = Assessment::new(states.clone(), p, &obs, 10_000, false).unwrap();
        assert!(q.quotient.is_some() && x.quotient.is_none() && q.build_evaluations == 0 && x.build_evaluations == 3 * 81);
        for ch in [vec![(1, 61, 60)], vec![(2, 139, 60), (3, 59, 140)], vec![(1, 60, 60), (2, 160, 160), (4, 61, 60)], vec![(4, 0, 0)]] {
            let (Verdict::Assessed(a), Verdict::Assessed(b)) = (q.observe(&ch), x.observe(&ch)) else { panic!() };
            assert_eq!((a.admissible_after, a.changed_memberships, a.decision_required), (b.admissible_after, b.changed_memberships, b.decision_required), "{ch:?}");
            assert_eq!(a.policy_evaluations, 0);
            for s in 1..=4 { assert_eq!(q.membership(s), x.membership(s), "slot {s} after {ch:?}"); }
        }
        let expect: u128 = [(60, 60), (160, 160), (59, 140), (0, 0)].iter().map(|&(e, w)| direct(&p, &states, e, w).count_ones() as u128).sum();
        assert_eq!(q.count(), expect);
        assert!(matches!(q.observe(&[(9, 60, 60)]), Verdict::Unknown(_)), "unknown slot");
        assert!(matches!(q.observe(&[(1, 60_000, 60)]), Verdict::Unknown(_)), "out of evidenced range");
        assert_eq!(q.count(), expect, "Unknown leaves the state unchanged");
    }
    #[test]
    fn no_certificate_falls_back_to_exact_keys() {
        let p = TwoSite { local: u64::MAX, ..Default::default() };
        let x = Assessment::new(grid(2), p, &[(1, 60, 60)], 10_000, true).unwrap();
        assert!(x.quotient.is_none(), "overflowing parameters give no certificate");
    }
}
