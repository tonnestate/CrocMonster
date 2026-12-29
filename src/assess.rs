//! Incremental operational assessment (TC-008B §5, §12) on RustedDuck's dependency graph.
//!
//! The observations are a source factor D[slot, east, west] (one row per slot), the policy is a source factor
//! A[east, west, state] holding the certified admissibility of each operating state for each observed demand pair, and the
//! memberships are the derived node M = project(D ⋈ A, [slot, state]). An observation change is applied as row edits on D
//! (`DependencyGraph::apply_rows`): RustedDuck recomputes only the nodes the edit reaches, keeps unchanged values shared
//! and stops propagation where an output is equal. A demand pair not yet covered by A changes an applicability condition:
//! its admissibility rows are added to A in the same update. Weights are natural numbers (u128 counts), the kernel domain
//! of the dependency graph. Missing or out-of-range evidence yields `Unknown` and leaves the state unchanged.
use rustedduck::dependency::{DependencyBuilder, DependencyGraph, FactorRowEdit, NodeId};
use rustedduck::Factor;
use std::collections::{BTreeMap, BTreeSet};


const SLOT: u32 = 0;
const EAST: u32 = 1;
const WEST: u32 = 2;
const STATE: u32 = 3;
const WORK: usize = 50_000_000;

/// The admissibility predicate of the policy: (state, east, west) -> admissible.
pub type Policy = fn(&[u64; 4], u64, u64) -> bool;

/// Two-site capacity policy of the published decision-equivalence workload: state (a, b, c, d) = units of four kinds,
/// demand (east, west); shared capacity 80c + 60d, survivor capacity min(80c, 60d), local cover 100 per a (east), b (west).
pub fn two_site(s: &[u64; 4], e: u64, w: u64) -> bool {
    let [a, b, c, d] = *s;
    let (shared, survivor) = (80 * c + 60 * d, (80 * c).min(60 * d));
    let (re, rw) = (e.saturating_sub(100 * a), w.saturating_sub(100 * b));
    e <= 160 && w <= 160 && e + rw <= shared && w + re <= shared && re + rw <= survivor
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct Report {
    pub changed_slots: usize,
    pub admissible_before: u128,
    pub admissible_after: u128,
    pub changed_memberships: usize,
    /// A new decision is required iff some membership changed.
    pub decision_required: bool,
    pub policy_rows_added: usize,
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
    m: NodeId,
    total: NodeId,
    obs: BTreeMap<u64, (u64, u64)>,
    pairs: BTreeSet<(u64, u64)>,
    states: Vec<[u64; 4]>,
    policy: Policy,
    max_demand: u64,
}

fn rows_of(states: &[[u64; 4]], policy: Policy, e: u64, w: u64) -> Vec<(Vec<u64>, u128)> {
    states.iter().enumerate().filter(|(_, s)| policy(s, e, w)).map(|(i, _)| (vec![e, w, i as u64], 1)).collect()
}

impl Assessment {
    pub fn new(states: Vec<[u64; 4]>, policy: Policy, obs: &[(u64, u64, u64)], max_demand: u64) -> Result<Self, String> {
        let obs: BTreeMap<u64, (u64, u64)> = obs.iter().map(|&(s, e, w)| (s, (e, w))).collect();
        if obs.values().any(|&(e, w)| e > max_demand || w > max_demand) { return Err("observation out of range".into()); }
        let pairs: BTreeSet<(u64, u64)> = obs.values().copied().collect();
        let mut b = DependencyBuilder::new(WORK);
        let d = b.source(Factor::new(vec![SLOT, EAST, WEST], obs.iter().map(|(&s, &(e, w))| (vec![s, e, w], 1u128))).map_err(|e| format!("{e:?}"))?).map_err(|e| format!("{e:?}"))?;
        let a = b.source(Factor::new(vec![EAST, WEST, STATE], pairs.iter().flat_map(|&(e, w)| rows_of(&states, policy, e, w))).map_err(|e| format!("{e:?}"))?).map_err(|e| format!("{e:?}"))?;
        let j = b.join(d, a).map_err(|e| format!("{e:?}"))?;
        let m = b.project(j, &[SLOT, STATE]).map_err(|e| format!("{e:?}"))?;
        let total = b.project(m, &[]).map_err(|e| format!("{e:?}"))?;
        Ok(Self { g: b.finish(), d, a, m, total, obs, pairs, states, policy, max_demand })
    }

    fn count(&self) -> u128 { self.g.value(self.total).map(|v| v.rows().values().sum()).unwrap_or(0) }

    /// Memberships of one slot (the states admissible for its current observation).
    fn members(g: &DependencyGraph, m: NodeId, slot: u64) -> BTreeSet<u64> {
        g.value(m).map(|v| v.rows().range(vec![slot]..vec![slot + 1]).filter(|(_, &x)| x > 0).map(|(k, _)| k[1]).collect()).unwrap_or_default()
    }

    /// Applies observation changes (slot, east, west). Unknown slots or out-of-range values: `Unknown`, nothing changes.
    pub fn observe(&mut self, changes: &[(u64, u64, u64)]) -> Verdict {
        let mut edits = vec![];
        let mut new_pairs = BTreeSet::new();
        let mut slots = BTreeSet::new();
        for &(s, e, w) in changes {
            let Some(&(oe, ow)) = self.obs.get(&s) else { return Verdict::Unknown(format!("no prior observation for slot {s}")) };
            if e > self.max_demand || w > self.max_demand { return Verdict::Unknown(format!("slot {s}: demand outside the evidenced range")); }
            if !slots.insert(s) { return Verdict::Unknown(format!("slot {s}: two observations in one update")); }
            if (oe, ow) == (e, w) { continue; }
            edits.push(FactorRowEdit { source: self.d, coordinate: vec![s, oe, ow], expected: 1, replacement: 0 });
            edits.push(FactorRowEdit { source: self.d, coordinate: vec![s, e, w], expected: 0, replacement: 1 });
            if !self.pairs.contains(&(e, w)) { new_pairs.insert((e, w)); }
        }
        let changed: Vec<u64> = changes.iter().filter(|c| self.obs.get(&c.0) != Some(&(c.1, c.2))).map(|c| c.0).collect();
        let added: Vec<(Vec<u64>, u128)> = new_pairs.iter().flat_map(|&(e, w)| rows_of(&self.states, self.policy, e, w)).collect();
        edits.extend(added.iter().map(|(k, _)| FactorRowEdit { source: self.a, coordinate: k.clone(), expected: 0, replacement: 1 }));
        let before = self.count();
        let mut r = Report { changed_slots: changed.len(), admissible_before: before, admissible_after: before, policy_rows_added: added.len(), ..Default::default() };
        if edits.is_empty() { return Verdict::Assessed(r); }
        let (next, st) = match self.g.apply_rows(edits, WORK) { Ok(x) => x, Err(e) => return Verdict::Unknown(format!("update rejected: {e:?}")) };
        r.changed_memberships = changed.iter().map(|&s| Self::members(&self.g, self.m, s).symmetric_difference(&Self::members(&next, self.m, s)).count()).sum();
        (r.recomputed_nodes, r.unchanged_results, r.shared_values, r.work_units) = (st.recomputed_nodes, st.unchanged_results, st.shared_values, st.work_units);
        self.g = next;
        for &(s, e, w) in changes { self.obs.insert(s, (e, w)); }
        self.pairs.extend(new_pairs);
        r.admissible_after = self.count();
        r.decision_required = r.changed_memberships > 0;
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
    #[test]
    fn single_slot_change_recomputes_and_counts_memberships() {
        let states = grid(2);
        // brute force reference: the predicate evaluated directly
        let direct = |e, w| states.iter().filter(|s| two_site(s, e, w)).count() as u128;
        let mut x = Assessment::new(states.clone(), two_site, &[(1, 60, 60), (2, 140, 60)], 10_000).unwrap();
        assert_eq!(x.count(), direct(60, 60) + direct(140, 60));
        let Verdict::Assessed(r) = x.observe(&[(1, 61, 60)]) else { panic!() };
        assert_eq!((r.admissible_before, r.admissible_after), (direct(60, 60) + direct(140, 60), direct(61, 60) + direct(140, 60)));
        let flips = states.iter().filter(|s| two_site(s, 60, 60) != two_site(s, 61, 60)).count();
        assert_eq!(r.changed_memberships, flips);
        assert_eq!(r.decision_required, flips > 0);
        assert!(r.policy_rows_added > 0 && r.recomputed_nodes == 3, "{r:?}"); // join, memberships, total; both sources edited
        // an equal-output change: memberships unchanged, no new decision
        let Verdict::Assessed(r) = x.observe(&[(2, 140, 60)]) else { panic!() };
        assert_eq!((r.changed_slots, r.changed_memberships, r.decision_required), (0, 0, false));
        assert!(matches!(x.observe(&[(9, 60, 60)]), Verdict::Unknown(_)), "unknown slot");
        assert!(matches!(x.observe(&[(1, 60_000, 60)]), Verdict::Unknown(_)), "out of evidenced range");
        assert_eq!(x.count(), direct(61, 60) + direct(140, 60), "Unknown leaves the state unchanged");
    }
}
