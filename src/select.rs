//! Automatic selection of an exact procedure from the algebra of the
//! constraint language (Schaefer's dichotomy for Boolean CSP; Bulatov/Zhuk
//! in general): a relation closed under a polymorphism admits the matching
//! polynomial algorithm. Every constraint of an instance is tested for
//! closure under the six Schaefer polymorphisms; the instance gets the
//! intersection, and the first applicable route runs:
//!   0-valid / 1-valid  -> constant witness
//!   affine (minority)  -> Gaussian elimination over GF(2); count = 2^(n-rank)
//!   bijunctive (majority) -> 2-SAT on the binary projections (SCC)
//!   Horn (AND) / dual-Horn (OR) -> least / greatest fixpoint
//!   none -> the generic exact kernel (`Instance::solve` / `count`).
//! Every witness is checked against the original constraints.

use crate::constraint::{Answer, Constraint, Instance};
use rustedduck::Var;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Route {
    ZeroValid,
    OneValid,
    Affine,
    Bijunctive,
    Horn,
    DualHorn,
    Matching,
    Search,
    Compensate,
    Kernel,
}

/// Node budget of the search route tried before compensation (run14).
pub const SEARCH_BUDGET: u64 = 2000;

/// Closure flags in the order of `Route` (first six).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Closure(pub [bool; 6]);

fn scope(c: &Constraint) -> Vec<Var> {
    let mut s: Vec<Var> = match c {
        Constraint::ExactOne(v) | Constraint::Xor(v, _) => v.clone(),
        Constraint::Clause(l) => l.iter().map(|p| p.0).collect(),
    };
    s.sort_unstable();
    s.dedup();
    s
}

/// The relation of `c` as bitmasks over its sorted scope (bit i = scope[i]).
fn relation(c: &Constraint, s: &[Var]) -> Option<Vec<u64>> {
    if s.len() > 16 {
        return None;
    }
    let n = s.iter().max().map_or(0, |m| *m as usize + 1);
    let mut x = vec![false; n];
    let mut out = Vec::new();
    for m in 0u64..1 << s.len() {
        for (i, v) in s.iter().enumerate() {
            x[*v as usize] = m >> i & 1 == 1;
        }
        if c.holds(&x) {
            out.push(m);
        }
    }
    Some(out)
}

pub fn closure_of(rel: &[u64], k: usize) -> Closure {
    let full = if k == 64 { u64::MAX } else { (1u64 << k) - 1 };
    let has = |t: u64| rel.binary_search(&t).is_ok();
    let bin = |f: &dyn Fn(u64, u64) -> u64| rel.iter().all(|&a| rel.iter().all(|&b| has(f(a, b) & full)));
    // Ternary closure is O(|R|^3); skip (= not closed) for large relations.
    let small = rel.len() <= 128;
    let ter = |f: &dyn Fn(u64, u64, u64) -> u64| {
        small && rel.iter().all(|&a| rel.iter().all(|&b| rel.iter().all(|&c| has(f(a, b, c) & full))))
    };
    Closure([
        has(0),
        has(full),
        ter(&|a, b, c| a ^ b ^ c),
        ter(&|a, b, c| (a & b) | (b & c) | (a & c)),
        bin(&|a, b| a & b),
        bin(&|a, b| a | b),
    ])
}

pub fn classify(inst: &Instance) -> (Closure, Vec<(Vec<Var>, Vec<u64>)>) {
    let mut all = [true; 6];
    let mut rels = Vec::new();
    for c in &inst.constraints {
        let s = scope(c);
        match relation(c, &s) {
            Some(r) => {
                let cl = closure_of(&r, s.len());
                for i in 0..6 {
                    all[i] &= cl.0[i];
                }
                rels.push((s, r));
            }
            None => {
                all = [false; 6];
                rels.push((s, Vec::new()));
            }
        }
    }
    (Closure(all), rels)
}

/// GF(2) rows over n variables: (bits, rhs).
type Row = (Vec<u64>, bool);

fn affine_rows(s: &[Var], rel: &[u64], n: usize) -> Option<Vec<Row>> {
    // R = t0 + V. Equations: a basis of the annihilator of V, with rhs a·t0.
    let t0 = *rel.first()?;
    let k = s.len();
    let mut basis: Vec<u64> = Vec::new();
    for &t in rel {
        let mut d = t ^ t0;
        for b in &basis {
            d = d.min(d ^ b);
        }
        if d != 0 {
            basis.push(d);
            basis.sort_unstable_by(|a, b| b.cmp(a));
        }
    }
    let mut rows = Vec::new();
    for a in 1u64..1 << k {
        if basis.iter().all(|v| (v & a).count_ones() % 2 == 0) {
            let mut bits = vec![0u64; n.div_ceil(64)];
            for i in 0..k {
                if a >> i & 1 == 1 {
                    let v = s[i] as usize;
                    bits[v / 64] |= 1 << (v % 64);
                }
            }
            rows.push((bits, (a & t0).count_ones() % 2 == 1));
        }
    }
    Some(rows)
}

/// Gaussian elimination: None if inconsistent, else (witness with free = 0, rank).
fn gauss(mut rows: Vec<Row>, n: usize) -> Option<(Vec<bool>, usize)> {
    let mut pivots: Vec<(usize, usize)> = Vec::new();
    let mut r = 0;
    for col in 0..n {
        let (w, b) = (col / 64, 1u64 << (col % 64));
        let Some(p) = (r..rows.len()).find(|&i| rows[i].0[w] & b != 0) else { continue };
        rows.swap(r, p);
        let (pr, prhs) = rows[r].clone();
        for (i, row) in rows.iter_mut().enumerate() {
            if i != r && row.0[w] & b != 0 {
                for (x, y) in row.0.iter_mut().zip(&pr) {
                    *x ^= y;
                }
                row.1 ^= prhs;
            }
        }
        pivots.push((r, col));
        r += 1;
    }
    if rows[r..].iter().any(|row| row.1) {
        return None;
    }
    let mut x = vec![false; n];
    for &(i, col) in &pivots {
        x[col] = rows[i].1; // free variables are 0, so the pivot equals the rhs
    }
    Some((x, r))
}

fn two_sat(rels: &[(Vec<Var>, Vec<u64>)], n: usize) -> Option<Vec<bool>> {
    // Literal node: 2v = v true, 2v+1 = v false. A bijunctive relation equals
    // the conjunction of its unary and binary projections.
    let mut g: Vec<Vec<usize>> = vec![Vec::new(); 2 * n];
    let lit = |v: Var, val: bool| 2 * v as usize + (!val) as usize;
    let mut clause = |a: usize, b: usize| {
        g[a ^ 1].push(b);
        g[b ^ 1].push(a);
    };
    for (s, rel) in rels {
        for i in 0..s.len() {
            for vi in [false, true] {
                if !rel.iter().any(|t| (t >> i & 1 == 1) == vi) {
                    let l = lit(s[i], !vi);
                    clause(l, l);
                }
            }
            for j in i + 1..s.len() {
                for (vi, vj) in [(false, false), (false, true), (true, false), (true, true)] {
                    if !rel.iter().any(|t| (t >> i & 1 == 1) == vi && (t >> j & 1 == 1) == vj) {
                        clause(lit(s[i], !vi), lit(s[j], !vj));
                    }
                }
            }
        }
    }
    // Kosaraju, iterative.
    let m = 2 * n;
    let mut rg: Vec<Vec<usize>> = vec![Vec::new(); m];
    for (u, es) in g.iter().enumerate() {
        for &v in es {
            rg[v].push(u);
        }
    }
    let mut order = Vec::with_capacity(m);
    let mut seen = vec![false; m];
    for s in 0..m {
        if seen[s] {
            continue;
        }
        let mut st = vec![(s, 0usize)];
        seen[s] = true;
        while let Some((u, i)) = st.pop() {
            if i < g[u].len() {
                st.push((u, i + 1));
                let v = g[u][i];
                if !seen[v] {
                    seen[v] = true;
                    st.push((v, 0));
                }
            } else {
                order.push(u);
            }
        }
    }
    let mut comp = vec![usize::MAX; m];
    let mut c = 0;
    for &s in order.iter().rev() {
        if comp[s] != usize::MAX {
            continue;
        }
        let mut st = vec![s];
        comp[s] = c;
        while let Some(u) = st.pop() {
            for &v in &rg[u] {
                if comp[v] == usize::MAX {
                    comp[v] = c;
                    st.push(v);
                }
            }
        }
        c += 1;
    }
    // Components are numbered in topological order of the condensation;
    // a variable is true when its true literal comes later.
    (0..n)
        .map(|v| (comp[2 * v] != comp[2 * v + 1]).then(|| comp[2 * v] > comp[2 * v + 1]))
        .collect()
}

/// Least model of AND-closed relations (Horn); `dual` = greatest model of OR-closed ones.
fn fixpoint(rels: &[(Vec<Var>, Vec<u64>)], n: usize, dual: bool) -> Option<Vec<bool>> {
    let mut x = vec![dual; n];
    loop {
        let mut changed = false;
        for (s, rel) in rels {
            let cur: u64 = s.iter().enumerate().map(|(i, v)| (x[*v as usize] as u64) << i).sum();
            if rel.binary_search(&cur).is_ok() {
                continue;
            }
            // Meet (join) of all tuples above (below) the current point.
            let full = (1u64 << s.len()) - 1;
            let cand: Vec<u64> = rel.iter().copied().filter(|t| if dual { t & cur == *t } else { t & cur == cur }).collect();
            let t = if dual { cand.iter().fold(0, |a, b| a | b) } else { cand.iter().fold(full, |a, b| a & b) };
            if cand.is_empty() {
                return None;
            }
            for (i, v) in s.iter().enumerate() {
                x[*v as usize] = t >> i & 1 == 1;
            }
            changed = true;
        }
        if !changed {
            return Some(x);
        }
    }
}

/// Decide (with a checked witness) by the cheapest applicable route.
/// V28 Prop 5.6 (occurrence-two matching): positive exact-one constraints in which every variable
/// occurs at most twice (in distinct constraints) are decided by a perfect matching. Clause vertices;
/// a variable in two constraints is an edge between them, a variable in one is an edge to a private
/// dummy; dummies form a clique (one extra dummy for parity). Matched variable edges are set to 1.
/// None: the instance is outside this class.
fn exact_one_matching(inst: &Instance) -> Option<Option<Vec<bool>>> {
    use petgraph::graph::UnGraph;
    let n = inst.vars as usize;
    let mut occ: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (j, c) in inst.constraints.iter().enumerate() {
        let Constraint::ExactOne(v) = c else { return None };
        let mut s = v.clone();
        s.sort_unstable();
        if s.windows(2).any(|w| w[0] == w[1]) {
            return None;
        }
        for &x in v {
            occ[x as usize].push(j);
        }
    }
    if occ.iter().any(|o| o.len() > 2) {
        return None;
    }
    let m = inst.constraints.len();
    let mut g = UnGraph::<(), u32>::new_undirected();
    let clause: Vec<_> = (0..m).map(|_| g.add_node(())).collect();
    let mut dummies = Vec::new();
    let mut var_of = std::collections::HashMap::new();
    for (x, o) in occ.iter().enumerate() {
        let (a, b) = match o.as_slice() {
            [a, b] => (clause[*a], clause[*b]),
            [a] => {
                let d = g.add_node(());
                dummies.push(d);
                (clause[*a], d)
            }
            _ => continue,
        };
        g.add_edge(a, b, x as u32);
        var_of.insert((a.min(b), a.max(b)), x);
    }
    if (m + dummies.len()) % 2 == 1 {
        dummies.push(g.add_node(()));
    }
    for i in 0..dummies.len() {
        for k in i + 1..dummies.len() {
            g.add_edge(dummies[i], dummies[k], u32::MAX);
        }
    }
    let mt = petgraph::algo::maximum_matching(&g);
    if !mt.is_perfect() {
        return Some(None);
    }
    let mut x = vec![false; n];
    for (a, b) in mt.edges() {
        if let Some(&v) = var_of.get(&(a.min(b), a.max(b))) {
            x[v] = true;
        }
    }
    Some(Some(x))
}

/// V28 Prop 5.7 (component-parity quotient): exact-one, every variable in at most three distinct
/// clauses. Occurrence-three variables t must satisfy Pt = c (each matching component that has no
/// private variable keeps an even number of clauses); each of the 2^{d_B} solutions is tested for
/// disjointness and then by the occurrence-two matching route (Prop 5.6).
pub const MAX_QUOTIENT_DIM: u32 = 12;

fn exact_one_quotient(inst: &Instance) -> Option<Option<Vec<bool>>> {
    let n = inst.vars as usize;
    let m = inst.constraints.len();
    let mut occ: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (j, c) in inst.constraints.iter().enumerate() {
        let Constraint::ExactOne(v) = c else { return None };
        for &x in v {
            if occ[x as usize].contains(&j) {
                return None;
            }
            occ[x as usize].push(j);
        }
    }
    let t: Vec<usize> = (0..n).filter(|&x| occ[x].len() == 3).collect();
    if t.is_empty() || t.len() > 128 || occ.iter().any(|o| o.len() > 3) {
        if std::env::var_os("SEL_DEBUG").is_some() {
            eprintln!("quotient skip: t={} maxocc={}", t.len(), occ.iter().map(|o| o.len()).max().unwrap_or(0));
        }
        return None;
    }
    // components of the occurrence-two graph on clauses
    let mut up: Vec<usize> = (0..m).collect();
    fn find(up: &mut [usize], a: usize) -> usize {
        let mut a = a;
        while up[a] != a {
            up[a] = up[up[a]];
            a = up[a];
        }
        a
    }
    for o in &occ {
        if let [a, b] = o.as_slice() {
            let (ra, rb) = (find(&mut up, *a), find(&mut up, *b));
            up[ra] = rb;
        }
    }
    let mut free = vec![false; m];
    let mut row = vec![0u128; m];
    let mut size = vec![0u8; m];
    for j in 0..m {
        let r = find(&mut up, j);
        size[r] ^= 1;
    }
    for o in &occ {
        if let [a] = o.as_slice() {
            let r = find(&mut up, *a);
            free[r] = true;
        }
    }
    for (k, &x) in t.iter().enumerate() {
        for &j in &occ[x] {
            let r = find(&mut up, j);
            row[r] ^= 1u128 << k;
        }
    }
    // Gauss over GF(2): rows (mask, rhs) for non-free components
    let mut rows: Vec<(u128, u8)> = (0..m)
        .filter(|&j| up[j] == j && !free[j])
        .map(|j| (row[j], size[j]))
        .collect();
    let mut pivots = Vec::new();
    for bit in 0..t.len() {
        let Some(i) = (pivots.len()..rows.len()).find(|&i| rows[i].0 >> bit & 1 == 1) else { continue };
        rows.swap(pivots.len(), i);
        let p = rows[pivots.len()];
        for (k, r) in rows.iter_mut().enumerate() {
            if k != pivots.len() && r.0 >> bit & 1 == 1 {
                r.0 ^= p.0;
                r.1 ^= p.1;
            }
        }
        pivots.push(bit);
    }
    if rows[pivots.len()..].iter().any(|r| r.1 == 1) {
        return Some(None); // Pt = c inconsistent
    }
    let freebits: Vec<usize> = (0..t.len()).filter(|b| !pivots.contains(b)).collect();
    if freebits.len() as u32 > MAX_QUOTIENT_DIM {
        if std::env::var_os("SEL_DEBUG").is_some() {
            eprintln!("quotient skip: free={} t={}", freebits.len(), t.len());
        }
        return None;
    }
    for combo in 0u64..1 << freebits.len() {
        let mut sel = 0u128;
        for (i, &b) in freebits.iter().enumerate() {
            sel |= ((combo >> i & 1) as u128) << b;
        }
        for (i, &b) in pivots.iter().enumerate() {
            let r = rows[i];
            let v = r.1 as u128 ^ ((r.0 & sel & !(1u128 << b)).count_ones() as u128 & 1);
            sel |= v << b;
        }
        let mut covered = vec![false; m];
        let mut ok = true;
        for (k, &x) in t.iter().enumerate() {
            if sel >> k & 1 == 1 {
                for &j in &occ[x] {
                    ok &= !std::mem::replace(&mut covered[j], true);
                }
            }
        }
        if !ok {
            continue;
        }
        let constraints = inst
            .constraints
            .iter()
            .enumerate()
            .filter(|(j, _)| !covered[*j])
            .map(|(_, c)| match c {
                Constraint::ExactOne(v) => {
                    // a variable that also sits in a covered clause must be 0 there
                    Constraint::ExactOne(
                        v.iter()
                            .copied()
                            .filter(|&x| occ[x as usize].len() < 3 && occ[x as usize].iter().all(|&j| !covered[j]))
                            .collect(),
                    )
                }
                _ => unreachable!(),
            })
            .collect();
        let reduced = Instance { vars: inst.vars, constraints };
        if let Some(Some(mut x)) = exact_one_matching(&reduced) {
            for (k, &v) in t.iter().enumerate() {
                x[v] = sel >> k & 1 == 1;
            }
            return Some(Some(x));
        }
    }
    Some(None)
}

/// run18: pairwise at-most-one written as 1-in-3 with a private slack, x_a + x_b + z = 1 (z in no other constraint).
/// A clique C of such pairs is replaced by one ExactOne(C ∪ {fresh slack}): both say Σ_C x ≤ 1, the private z are then free and
/// are recomputed as z = 1 − x_a − x_b. Same solutions on all other variables, so UNSAT is preserved and witnesses map back.
/// Returns the rewritten instance and the removed (a, b, z) triples, or None if no clique of size ≥ 3 exists.
fn amo_cliques(inst: &Instance) -> Option<(Instance, Vec<(Var, Var, Var)>)> {
    use std::collections::{BTreeMap, BTreeSet};
    let mut occ: BTreeMap<Var, usize> = BTreeMap::new();
    for c in &inst.constraints { for v in scope(c) { *occ.entry(v).or_default() += 1; } }
    let mut pair: BTreeMap<(Var, Var), (usize, Var)> = BTreeMap::new();
    for (j, c) in inst.constraints.iter().enumerate() {
        let Constraint::ExactOne(v) = c else { continue };
        if v.len() != 3 { continue }
        for k in 0..3 {
            let (z, a, b) = (v[k], v[(k + 1) % 3], v[(k + 2) % 3]);
            if occ[&z] == 1 && a != b && occ[&a] > 1 && occ[&b] > 1 { pair.entry((a.min(b), a.max(b))).or_insert((j, z)); break }
        }
    }
    let mut adj: BTreeMap<Var, BTreeSet<Var>> = BTreeMap::new();
    for &(a, b) in pair.keys() { adj.entry(a).or_default().insert(b); adj.entry(b).or_default().insert(a); }
    let (mut covered, mut cliques) = (BTreeSet::new(), Vec::new());
    for &(a, b) in pair.keys() {
        if covered.contains(&(a, b)) { continue }
        let mut c = vec![a, b];
        for &v in &adj[&a] { if !c.contains(&v) && c.iter().all(|u| adj[u].contains(&v)) { c.push(v); } }
        if c.len() < 3 { continue }
        for i in 0..c.len() { for j in i + 1..c.len() { covered.insert((c[i].min(c[j]), c[i].max(c[j]))); } }
        cliques.push(c);
    }
    if cliques.is_empty() { return None }
    let drop: BTreeSet<usize> = covered.iter().map(|k| pair[k].0).collect();
    let removed = covered.iter().map(|k| (k.0, k.1, pair[k].1)).collect();
    let mut vars = inst.vars;
    let mut constraints: Vec<Constraint> = inst.constraints.iter().enumerate().filter(|(j, _)| !drop.contains(j)).map(|(_, c)| c.clone()).collect();
    for mut c in cliques { c.push(vars); vars += 1; constraints.push(Constraint::ExactOne(c)); }
    Some((Instance { vars, constraints }, removed))
}

pub fn solve(inst: &Instance) -> (Answer, Route) {
    solve_with(inst, std::env::var_os("NO_SEARCH").is_none())
}

/// `search`: try the budgeted search route before compensation.
pub fn solve_with(inst: &Instance, search: bool) -> (Answer, Route) {
    let n = inst.vars as usize;
    let (cl, rels) = classify(inst);
    let checked = |x: Vec<bool>, r: Route| {
        assert!(inst.check(&x), "route {r:?} produced a witness that fails the check");
        (Answer::Sat(x), r)
    };
    if cl.0[0] {
        return checked(vec![false; n], Route::ZeroValid);
    }
    if cl.0[1] {
        return checked(vec![true; n], Route::OneValid);
    }
    if cl.0[2] {
        let rows: Option<Vec<Row>> = rels.iter().map(|(s, r)| affine_rows(s, r, n)).collect::<Option<Vec<_>>>().map(|v| v.concat());
        return match rows.and_then(|r| gauss(r, n)) {
            Some((x, _)) => checked(x, Route::Affine),
            None => (Answer::Unsat, Route::Affine),
        };
    }
    if cl.0[3] {
        return match two_sat(&rels, n) {
            Some(x) => checked(x, Route::Bijunctive),
            None => (Answer::Unsat, Route::Bijunctive),
        };
    }
    for (flag, dual, route) in [(cl.0[4], false, Route::Horn), (cl.0[5], true, Route::DualHorn)] {
        if flag {
            return match fixpoint(&rels, n, dual) {
                Some(x) => checked(x, route),
                None => (Answer::Unsat, route),
            };
        }
    }
    if let Some(r) = exact_one_matching(inst).or_else(|| exact_one_quotient(inst)) {
        return match r {
            Some(x) => checked(x, Route::Matching),
            None => (Answer::Unsat, Route::Matching),
        };
    }
    if let Some((rw, removed)) = amo_cliques(inst) {
        if let Some(r) = exact_one_matching(&rw).or_else(|| exact_one_quotient(&rw)) {
            return match r {
                Some(mut x) => {
                    x.truncate(n);
                    for (a, b, z) in removed { x[z as usize] = !(x[a as usize] || x[b as usize]); }
                    checked(x, Route::Matching)
                }
                None => (Answer::Unsat, Route::Matching),
            };
        }
    }
    // run14b: with an XOR part compensation is the faster exact route, search is tried without one
    if search && !inst.constraints.iter().any(|c| matches!(c, Constraint::Xor(..))) {
        if let Some(r) = crate::search::cnf(inst, 8).and_then(|c| crate::search::dpll(n, &c, SEARCH_BUDGET)) {
            return match r {
                Some(x) => checked(x, Route::Search),
                None => (Answer::Unsat, Route::Search),
            };
        }
    }
    // parity part present: affine branching (V28 Thm 5.13) before the kernel; measured 2026-12-24
    // median 0.34 ms vs 42 ms (mixed) and 0.64 ms vs 5.4 ms (1-in-3)
    if inst.constraints.iter().any(|c| !matches!(c, Constraint::Clause(_))) {
        if let Some((x, _)) = crate::compensate::solve(inst) {
            return match x {
                Some(x) => checked(x, Route::Compensate),
                None => (Answer::Unsat, Route::Compensate),
            };
        }
    }
    // run17b: compensation gave up with an XOR part present (x1+XOR, kernel 4-18 s at n=20): search before the kernel
    if search && inst.constraints.iter().any(|c| matches!(c, Constraint::Xor(..))) {
        if let Some(r) = crate::search::cnf(inst, 8).and_then(|c| crate::search::dpll(n, &c, SEARCH_BUDGET)) {
            return match r {
                Some(x) => checked(x, Route::Search),
                None => (Answer::Unsat, Route::Search),
            };
        }
    }
    (inst.solve().expect("kernel").0, Route::Kernel)
}

/// Exact count: affine instances in closed form (2^(n - rank)), then defect compensation
/// (compensate.rs, T269/T271) within a state budget, else the kernel.
pub fn count(inst: &Instance) -> (u128, Route) {
    let r = count_routed(inst);
    ROUTES.with(|m| *m.borrow_mut().entry(r.1).or_default() += 1);
    r
}

thread_local! {
    /// Routes taken by `count` on this thread since the last `take_routes` (execution receipt, observability only).
    static ROUTES: std::cell::RefCell<std::collections::BTreeMap<Route, u64>> = Default::default();
}

/// Routes taken by `count` on this thread since the last call, by name; resets the tally.
pub fn take_routes() -> std::collections::BTreeMap<String, u64> {
    ROUTES.with(|m| std::mem::take(&mut *m.borrow_mut())).into_iter().map(|(r, n)| (format!("{r:?}"), n)).collect()
}

fn count_routed(inst: &Instance) -> (u128, Route) {
    let n = inst.vars as usize;
    let (cl, rels) = classify(inst);
    if cl.0[2] && n < 128 {
        let rows: Option<Vec<Row>> = rels.iter().map(|(s, r)| affine_rows(s, r, n)).collect::<Option<Vec<_>>>().map(|v| v.concat());
        if let Some(rows) = rows {
            return (gauss(rows, n).map_or(0, |(_, rank)| 1u128 << (n - rank)), Route::Affine);
        }
    }
    // compensation pays when there is a parity part to absorb (measured 2026-12-24: on pure clause
    // families it was up to 25x slower than the kernel count)
    let parity = inst.constraints.iter().any(|c| !matches!(c, Constraint::Clause(_)));
    if let Some((c, _)) = parity.then(|| crate::compensate::count(inst, 1 << 10)).flatten() {
        return (c, Route::Compensate);
    }
    (inst.count().expect("kernel count"), Route::Kernel)
}

#[cfg(test)]
mod tests {
    use super::*;
    use Constraint::*;

    fn brute(inst: &Instance) -> u128 {
        (0u64..1 << inst.vars)
            .filter(|b| inst.check(&(0..inst.vars).map(|i| b >> i & 1 == 1).collect::<Vec<_>>()))
            .count() as u128
    }

    #[test]
    fn count_routes_are_tallied_per_thread() {
        take_routes();
        let x = Instance { vars: 3, constraints: vec![Xor(vec![0, 1, 2], true)] };
        assert_eq!(count(&x).0, 4);
        assert_eq!(count(&x).0, 4);
        assert_eq!(take_routes(), [("Affine".to_string(), 2)].into_iter().collect());
        assert!(take_routes().is_empty());
    }

    #[test]
    fn matching_route_agrees_with_brute_force() {
        matching_family(2, 500);
        matching_family(3, 300);
    }

    fn matching_family(cap: u32, want: usize) {
        let mut seed = 0x0dd_ba11_cafe_f00du64;
        let mut next = |m: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % m
        };
        let (mut hit, mut sat, mut unsat, mut q) = (0, 0, 0, 0);
        for _ in 0..2000 {
            let vars = 2 + next(10) as u32;
            let mut left: Vec<u32> = (0..vars).flat_map(|v| (0..cap).map(move |_| v)).collect(); // each variable at most cap times
            let mut cs = Vec::new();
            for _ in 0..1 + next(3 + 3 * cap as u64) {
                let mut v = Vec::new();
                for _ in 0..1 + next(3) {
                    if left.is_empty() { break }
                    let x = left.swap_remove(next(left.len() as u64) as usize);
                    if !v.contains(&x) { v.push(x) }
                }
                if !v.is_empty() { cs.push(ExactOne(v)) }
            }
            let inst = Instance { vars, constraints: cs };
            let (a, r) = solve(&inst);
            let b = brute(&inst);
            assert_eq!(matches!(a, Answer::Sat(_)), b > 0, "route {r:?}: {inst:?}");
            if r == Route::Matching {
                hit += 1;
                let mut o = vec![0; vars as usize];
                inst.constraints.iter().for_each(|c| scope(c).iter().for_each(|&v| o[v as usize] += 1));
                q += o.contains(&3) as usize;
                if b > 0 { sat += 1 } else { unsat += 1 }
            }
        }
        assert!(hit > want && sat > 0 && unsat > 0, "cap {cap}: matching {hit} sat {sat} unsat {unsat}");
        assert!(cap < 3 || q > 100, "quotient route (V28 Prop 5.7) hit {q} times");
    }

    #[test]
    fn routes_agree_with_brute_force() {
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut next = |m: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % m
        };
        let mut seen = std::collections::HashSet::new();
        for round in 0..3000 {
            let vars = 3 + next(8) as u32;
            let family = next(5);
            let mut cs = Vec::new();
            for _ in 0..1 + next(8) {
                let k = 1 + next(3) as usize;
                let mut v: Vec<Var> = (0..k).map(|_| next(vars as u64) as Var).collect();
                v.sort_unstable();
                v.dedup();
                cs.push(match family {
                    0 => Xor(v, next(2) == 1),                                       // affine
                    1 => Clause(v.iter().take(2).map(|&i| (i, next(2) == 1)).collect()), // bijunctive
                    2 => Clause(v.iter().enumerate().map(|(j, &i)| (i, j > 0)).collect()), // Horn: ≤ 1 positive
                    3 => Clause(v.iter().enumerate().map(|(j, &i)| (i, j == 0)).collect()), // ≤ 1 positive
                    _ => match next(3) { 0 => ExactOne(v), 1 => Xor(v, next(2) == 1), _ => Clause(v.into_iter().map(|i| (i, next(2) == 1)).collect()) },
                });
            }
            let inst = Instance { vars, constraints: cs };
            let b = brute(&inst);
            for search in [false, true] {
                let (a, r) = solve_with(&inst, search);
                seen.insert(r);
                assert_eq!(matches!(a, Answer::Sat(_)), b > 0, "round {round} route {r:?}: {inst:?}");
            }
            assert_eq!(count(&inst).0, b, "count, round {round}");
        }
        for r in [Route::Affine, Route::Bijunctive, Route::Horn, Route::Search, Route::Compensate] {
            assert!(seen.contains(&r), "route {r:?} never exercised: {seen:?}");
        }
    }

    /// run17b: T138 (x1, n=12) plus XORs; compensation gives up, search decides it before the kernel
    #[test]
    fn amo_clique_rewrite_preserves_answers() {
        // pigeons i in 0..=k, holes h in 0..k: x(i,h) = i*k+h; exact-one per pigeon; per hole every pigeon pair x+y+z = 1 with a private z
        for (k, extra) in [(3u32, 0u32), (3, 1), (2, 0), (2, 1)] {
            let p = k + extra; // extra > 0: fewer pigeons than holes+1 → SAT for p ≤ k
            let pig = if extra > 0 { k } else { k + 1 };
            let x = |i: u32, h: u32| i * p + h;
            let mut cs: Vec<Constraint> = (0..pig).map(|i| Constraint::ExactOne((0..p).map(|h| x(i, h)).collect())).collect();
            let mut next = pig * p;
            for h in 0..p { for i in 0..pig { for j in i + 1..pig { cs.push(Constraint::ExactOne(vec![x(i, h), x(j, h), next])); next += 1; } } }
            let inst = Instance { vars: next, constraints: cs };
            let (ans, route) = solve_with(&inst, false);
            assert_eq!(route, Route::Matching);
            assert_eq!(matches!(ans, Answer::Sat(_)), matches!(inst.solve().expect("kernel").0, Answer::Sat(_)), "k={k} extra={extra}");
        }
    }
    #[test]
    fn xor_instance_falls_back_to_search() {
        let (n, mut seed) = (12u32, 99u64);
        let mut below = |m: u32| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 33) % m as u64) as u32 };
        let (t, f, g, h) = (2 * n, 2 * n + 1, 2 * n + 2, 2 * n + 3);
        let mut cs = vec![ExactOne(vec![t, f, g]), ExactOne(vec![t, f, h]), ExactOne(vec![t, g, h])];
        cs.extend((0..n).map(|i| ExactOne(vec![i, n + i, f])));
        let mut next = 2 * n + 4;
        for _ in 0..6 * n {
            let s: Vec<u32> = (next..next + 3).collect();
            next += 3;
            cs.push(ExactOne(s.clone()));
            for &si in &s {
                let x = below(n);
                cs.push(ExactOne(vec![si, if below(2) == 1 { n + x } else { x }, next]));
                next += 1;
            }
        }
        for _ in 0..n / 2 {
            let mut v = Vec::new();
            while v.len() < 3 { let x = below(n); if !v.contains(&x) { v.push(x) } }
            cs.push(Xor(v, below(2) == 1));
        }
        let inst = Instance { vars: next, constraints: cs };
        let (a, r) = solve_with(&inst, true);
        assert_eq!(r, Route::Search);
        assert!(matches!(a, Answer::Unsat)); // T138 at density 6: unsatisfiable, as the independent DPLL of examples/constraint.rs reports for this family
    }
}
