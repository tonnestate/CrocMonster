//! Exact counting by defect compensation over the parity space (PNP-001 T269/T271, transferred).
//!
//! Sol(F) = A \ U B_j: A is the affine space cut out by every XOR constraint (and the parity part of
//! every exact-one constraint); each remaining constraint only removes points of A. Two steps:
//!   1. Local absorption (T271.1 R0/R1/R-empty, generalised): a constraint whose support on A,
//!      seen through at most three independent coordinates, is empty (UNSAT), full (drop it) or
//!      an affine subspace (move its equations into A and recompute). Each step keeps Sol(F) exact.
//!   2. Contraction (T271.2): #F = sum over z of prod_j w_j(L_j z), enumerated on the smaller of
//!      im L and ker L^T by RustedDuck's gf2 contraction.
//! Returns None when the instance is outside the representation (dim A > 128, a constraint of
//! local rank > 3, or the state budget); the caller then falls back to another exact route.

use crate::constraint::{Constraint, Instance};
use rustedduck::gf2::{contract_adaptive, contract_hybrid, mobius::MobiusBudget, recursive::RecursiveBudget, BinaryWeight, Gf2Error, HybridBudget};

type Row = (Vec<u64>, bool);

/// Branching-node budget; beyond it the caller falls back to another exact route.
pub const MAX_BRANCHES: usize = 1 << 16;
/// Cost guard for the hybrid fallback: after this many failed attempts without a success inside
/// one count call, branch directly (run8: failed attempts made 1in3 tails 10x, successes gave x1 3.5x).
// ponytail: fail-streak heuristic, replace with a per-route cost estimate if it misjudges a family
pub const HYBRID_FAIL_CAP: usize = 2;
/// Each hybrid route gets max_states / HYBRID_DIV (run12: div 4 keeps the x1 gain, 1in3 tail as with hybrid off).
pub const HYBRID_DIV: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub dim: usize,       // dim A after absorption = width of the contraction
    pub absorbed: usize,  // constraints moved into A or dropped
    pub blocks: usize,    // residual local factors
    pub states: usize,    // enumerated states reported by the contraction
    pub branches: usize,  // branching nodes (V28 Thm 5.13)
    pub phase: usize,     // rounds that found phase-cancellation equations (V28 Thm 5.15)
    pub core: usize,      // blocks set aside by core reduction and lifted afterwards (V28 Thm 5.23)
    pub dual: usize,      // decisions by reachable syndrome sets on the dual space (V28 Thm 6.3 + 6.8)
    pub hybrid: usize,    // counts finished by RustedDuck contract_hybrid (phase sums, Moebius, recursive separators ~ V28 Prop 5.20)
    pub hybrid_fail: usize, // contract_hybrid attempts that exceeded their budget
}

fn rref(mut rows: Vec<Row>, n: usize) -> Option<(Vec<Row>, Vec<usize>)> {
    let mut piv = Vec::new();
    let mut r = 0;
    for col in 0..n {
        let (w, b) = (col / 64, 1u64 << (col % 64));
        let Some(p) = (r..rows.len()).find(|&i| rows[i].0[w] & b != 0) else { continue };
        rows.swap(r, p);
        let pr = rows[r].clone();
        for (i, row) in rows.iter_mut().enumerate() {
            if i != r && row.0[w] & b != 0 {
                row.0.iter_mut().zip(&pr.0).for_each(|(x, y)| *x ^= y);
                row.1 ^= pr.1;
            }
        }
        piv.push(col);
        r += 1;
    }
    if rows[r..].iter().any(|row| row.1) {
        return None;
    }
    rows.truncate(r);
    Some((rows, piv))
}

fn row(n: usize, vars: &[u32], rhs: bool) -> Row {
    let mut v = vec![0u64; n.div_ceil(64)];
    for &i in vars {
        v[i as usize / 64] ^= 1 << (i % 64);
    }
    (v, rhs)
}

/// Local factors: each is a list of variables and a predicate on their values.
fn locals(c: &Constraint) -> Vec<Constraint> {
    match c {
        Constraint::Xor(..) => vec![],
        Constraint::ExactOne(v) if v.len() <= 2 => vec![],
        // parity 1 is in A: for three variables the only odd point to forbid is 111 (one defect of
        // rank 2 on A); for more, "no two are true"
        Constraint::ExactOne(v) if v.len() == 3 => vec![Constraint::Clause(v.iter().map(|&x| (x, false)).collect())],
        Constraint::ExactOne(v) => (0..v.len())
            .flat_map(|i| (i + 1..v.len()).map(move |j| (i, j)))
            .map(|(i, j)| Constraint::Clause(vec![(v[i], false), (v[j], false)]))
            .collect(),
        Constraint::Clause(_) => vec![c.clone()],
    }
}

fn affine_support(s: &[bool]) -> bool {
    let pts: Vec<usize> = (0..s.len()).filter(|&t| s[t]).collect();
    pts.iter().all(|&a| pts.iter().all(|&b| pts.iter().all(|&c| s[a ^ b ^ c])))
}

/// Measurement switches (read once): COMP_OFF=hybrid,dual disables, COMP_ON=core enables.
/// Core reduction is off by default: n = 3 repetitions (run10, 2026-12-25) showed it 15-24% slower
/// on the parity families that select routes here, because branching is cheaper at these sizes.
fn off(step: &str) -> bool {
    static ENV: std::sync::OnceLock<(String, String)> = std::sync::OnceLock::new();
    let (on, off) = ENV.get_or_init(|| (std::env::var("COMP_ON").unwrap_or_default(), std::env::var("COMP_OFF").unwrap_or_default()));
    let has = |l: &String| l.split(',').any(|s| s == step);
    if step == "core" { !has(on) || has(off) } else { has(off) }
}

struct Block {
    c: Constraint,
    vars: Vec<u32>, // basis variables (at most 3), t_b = x_{vars[b]} + c_{vars[b]}
    forms: Vec<u128>,
    sup: Vec<bool>,
}

enum Reduced {
    Unsat,
    Open { d: usize, x0: Vec<bool>, blocks: Vec<Block> },
}

fn span_mask(basis: &[(u32, u128)], f: u128) -> Option<usize> {
    (0..1usize << basis.len())
        .find(|&m| basis.iter().enumerate().fold(0u128, |a, (b, e)| if m >> b & 1 == 1 { a ^ e.1 } else { a }) == f)
}

/// Equations (over x) of the affine hull of the points `pts` of a block's local space.
fn hull_eqs(n: usize, pts: &[usize], r: usize, vars: &[u32], c: &dyn Fn(u32) -> bool) -> Vec<Row> {
    let t0 = pts[0];
    (1..1usize << r)
        .filter(|&m| pts.iter().all(|&t| (m & t).count_ones() & 1 == (m & t0).count_ones() & 1))
        .map(|m| {
            let vs: Vec<u32> = (0..r).filter(|b| m >> b & 1 == 1).map(|b| vars[b]).collect();
            let rhs = ((m & t0).count_ones() & 1 == 1) ^ vs.iter().fold(false, |a, &v| a ^ c(v));
            row(n, &vs, rhs)
        })
        .collect()
}

/// Absorb locally empty/full/affine constraints into A until none applies (T271.1 generalised).
/// None: outside the representation (dim A > 128 or local rank > 3).
fn reduce(n: usize, eqs: &mut Vec<Row>, mut pending: Vec<Constraint>, stats: &mut Stats) -> Option<Reduced> {
    loop {
        let Some((rows, piv)) = rref(eqs.clone(), n) else { return Some(Reduced::Unsat) };
        let d = n - piv.len();
        if d > 128 {
            return None;
        }
        let mut pr = vec![usize::MAX; n];
        piv.iter().enumerate().for_each(|(r, &c)| pr[c] = r);
        let mut fidx = vec![0usize; n];
        let mut k = 0;
        for i in 0..n {
            if pr[i] == usize::MAX {
                fidx[i] = k;
                k += 1;
            }
        }
        // x_i = c_i + form_i . z
        let param: Vec<(bool, u128)> = (0..n)
            .map(|i| match pr[i] {
                usize::MAX => (false, 1u128 << fidx[i]),
                r => {
                    let f = (0..n)
                        .filter(|&j| j != i && pr[j] == usize::MAX && rows[r].0[j / 64] >> (j % 64) & 1 == 1)
                        .fold(0u128, |f, j| f | 1u128 << fidx[j]);
                    (rows[r].1, f)
                }
            })
            .collect();
        let cv = |v: u32| param[v as usize].0;
        let mut blocks = Vec::new();
        let mut changed = false;
        for c in pending.drain(..) {
            let Constraint::Clause(lits) = &c else { unreachable!() };
            let mut basis: Vec<(u32, u128)> = Vec::new();
            for &(v, _) in lits {
                if span_mask(&basis, param[v as usize].1).is_none() {
                    basis.push((v, param[v as usize].1));
                }
            }
            if basis.len() > 3 {
                return None;
            }
            let r = basis.len();
            let coef: Vec<usize> = lits.iter().map(|&(v, _)| span_mask(&basis, param[v as usize].1).unwrap()).collect();
            // t_b is the value of basis form b, so x_v = c_v + parity(m & t)
            let sup: Vec<bool> = (0..1usize << r)
                .map(|t| lits.iter().zip(&coef).any(|(&(v, pos), &m)| (cv(v) ^ ((m & t).count_ones() & 1 == 1)) == pos))
                .collect();
            let pts: Vec<usize> = (0..sup.len()).filter(|&t| sup[t]).collect();
            let vars: Vec<u32> = basis.iter().map(|e| e.0).collect();
            if pts.is_empty() {
                return Some(Reduced::Unsat);
            }
            if pts.len() == sup.len() {
                stats.absorbed += 1;
                continue;
            }
            if affine_support(&sup) {
                eqs.extend(hull_eqs(n, &pts, r, &vars, &cv));
                stats.absorbed += 1;
                changed = true;
                continue;
            }
            blocks.push(Block { c, vars, forms: basis.iter().map(|e| e.1).collect(), sup });
        }
        if !changed {
            // phase cancellation (V28 Thm 5.15): affine members of the span of the rank-2 defects
            let free: Vec<usize> = (0..n).filter(|&i| pr[i] == usize::MAX).collect();
            match phase_equations(d, &blocks) {
                None => return Some(Reduced::Unsat),
                Some(found) if !found.is_empty() => {
                    for (lin, c) in found {
                        let vs: Vec<u32> = (0..d).filter(|&i| lin >> i & 1 == 1).map(|i| free[i] as u32).collect();
                        eqs.push(row(n, &vs, c));
                    }
                    stats.phase += 1;
                    changed = true;
                }
                _ => {}
            }
        }
        if changed {
            pending = blocks.into_iter().map(|b| b.c).collect();
            continue;
        }
        let x0 = (0..n).map(|i| param[i].0).collect();
        return Some(Reduced::Open { d, x0, blocks });
    }
}

/// V28 Thm 5.15 (phase cancellation is exact): every defect with one forbidden point on two forms
/// f, g is the product q = (f.z + a + 1)(g.z + b + 1), and q = 0 on Sol. A combination of such
/// products whose quadratic part cancels is an affine function vanishing on Sol. Returns the
/// equations lin.z = c found this way; None when the constant 1 is among them (UNSAT).
fn phase_equations(d: usize, blocks: &[Block]) -> Option<Vec<(u128, bool)>> {
    let words = (d * d).div_ceil(64).max(1);
    let mut rows: Vec<(Vec<u64>, u128, bool)> = Vec::new();
    for b in blocks {
        let pts: Vec<usize> = (0..b.sup.len()).filter(|&t| b.sup[t]).collect();
        if b.forms.len() != 2 || pts.len() != 3 {
            continue;
        }
        let t0 = (0..4).find(|t| !b.sup[*t]).unwrap();
        let (f, g) = (b.forms[0], b.forms[1]);
        let (a, bb) = (t0 & 1 == 0, t0 & 2 == 0); // a + 1 and b + 1
        let mut quad = vec![0u64; words];
        let mut lin = 0u128;
        for i in (0..d).filter(|i| f >> i & 1 == 1) {
            for k in (0..d).filter(|k| g >> k & 1 == 1) {
                if i == k {
                    lin ^= 1 << i; // z_i^2 = z_i
                } else {
                    let (lo, hi) = (i.min(k), i.max(k));
                    let bit = lo * d + hi;
                    quad[bit / 64] ^= 1 << (bit % 64);
                }
            }
        }
        if bb {
            lin ^= f;
        }
        if a {
            lin ^= g;
        }
        rows.push((quad, lin, a && bb));
    }
    // eliminate the quadratic part; rows that become zero there are affine members
    let mut r = 0;
    for col in 0..d * d {
        let (w, m) = (col / 64, 1u64 << (col % 64));
        let Some(p) = (r..rows.len()).find(|&i| rows[i].0[w] & m != 0) else { continue };
        rows.swap(r, p);
        let pr = rows[r].clone();
        for (i, row) in rows.iter_mut().enumerate() {
            if i != r && row.0[w] & m != 0 {
                row.0.iter_mut().zip(&pr.0).for_each(|(x, y)| *x ^= y);
                row.1 ^= pr.1;
                row.2 ^= pr.2;
            }
        }
        r += 1;
    }
    let mut out = Vec::new();
    for (_, lin, c) in &rows[r..] {
        if *lin == 0 {
            if *c {
                return None;
            }
            continue;
        }
        out.push((*lin, *c));
    }
    Some(out)
}

/// Disjoint affine pieces of a block's support (V28 Thm 5.13 branching, generalised to rank 3).
fn pieces(pts: Vec<usize>, r: usize, j: usize, out: &mut Vec<Vec<usize>>) {
    if pts.is_empty() {
        return;
    }
    let mut s = vec![false; 1 << r];
    pts.iter().for_each(|&t| s[t] = true);
    if affine_support(&s) || j >= r {
        out.push(pts);
        return;
    }
    let (p1, p0): (Vec<usize>, Vec<usize>) = pts.into_iter().partition(|&t| t >> j & 1 == 1);
    pieces(p1, r, j + 1, out);
    pieces(p0, r, j + 1, out);
}

fn branch(n: usize, eqs: &[Row], blocks: Vec<Block>, x0: &[bool]) -> Vec<(Vec<Row>, Vec<Constraint>)> {
    // fewest pieces first: rank-2 defects give the Fibonacci recurrence of V28 Thm 5.13
    let mut best = (usize::MAX, 0, Vec::new());
    for (i, b) in blocks.iter().enumerate() {
        let mut out = Vec::new();
        pieces((0..b.sup.len()).filter(|&t| b.sup[t]).collect(), b.vars.len(), 0, &mut out);
        if out.len() < best.0 {
            best = (out.len(), i, out);
        }
    }
    let (_, i, ps) = best;
    let vars = blocks[i].vars.clone();
    let rest: Vec<Constraint> = blocks.into_iter().enumerate().filter(|(j, _)| *j != i).map(|(_, b)| b.c).collect();
    let cv = |v: u32| x0[v as usize];
    ps.iter()
        .map(|p| {
            let mut e = eqs.to_vec();
            e.extend(hull_eqs(n, p, vars.len(), &vars, &cv));
            (e, rest.clone())
        })
        .collect()
}

fn start(inst: &Instance) -> (Vec<Row>, Vec<Constraint>) {
    let n = inst.vars as usize;
    let eqs = inst
        .constraints
        .iter()
        .filter_map(|c| match c {
            Constraint::Xor(v, p) => Some(row(n, v, *p)),
            Constraint::ExactOne(v) => Some(row(n, v, true)),
            Constraint::Clause(_) => None,
        })
        .collect();
    (eqs, inst.constraints.iter().flat_map(locals).collect())
}

fn hybrid_cap() -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("HYB_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(HYBRID_FAIL_CAP))
}

fn hybrid_div() -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("HYB_DIV").ok().and_then(|v| v.parse().ok()).unwrap_or(HYBRID_DIV).max(1))
}

fn count_rec(n: usize, mut eqs: Vec<Row>, pending: Vec<Constraint>, max_states: usize, stats: &mut Stats) -> Option<u128> {
    if stats.branches > MAX_BRANCHES {
        return None;
    }
    match reduce(n, &mut eqs, pending, stats)? {
        Reduced::Unsat => Some(0),
        Reduced::Open { d, blocks, .. } if blocks.is_empty() => (d < 128).then(|| 1u128 << d),
        Reduced::Open { d, x0, blocks } => {
            let tables: Vec<Vec<u128>> = blocks.iter().map(|b| b.sup.iter().map(|&s| s as u128).collect()).collect();
            let w: Vec<BinaryWeight> =
                blocks.iter().zip(&tables).map(|(b, t)| BinaryWeight { forms: &b.forms, weights: t }).collect();
            // gf2::contract stacks all forms into one u128 coordinate space: more than 128 forms
            // is a representation limit, handled like an exceeded state budget (branch first)
            let k: usize = blocks.iter().map(|b| b.forms.len()).sum();
            let res = if k > 128 { Err(Gf2Error::StateBudget) } else { contract_adaptive(d, &w, max_states) };
            // adaptive contraction over budget: the hybrid routes with the same per-route allowance before branching
            let res = match res {
                Err(Gf2Error::StateBudget)
                    if k <= 128 && !off("hybrid") && (stats.hybrid > 0 || stats.hybrid_fail < hybrid_cap()) =>
                {
                    let m = (max_states / hybrid_div()).max(1);
                    let b = HybridBudget {
                        states: m,
                        spectral_products: m,
                        phase_sums: m,
                        mobius: MobiusBudget { intersections: m, terms: m },
                        recursive: RecursiveBudget { nodes: m, interfaces: m },
                    };
                    let t0 = std::time::Instant::now();
                    let hr = contract_hybrid(d, &w, b);
                    if std::env::var_os("COMP_DEBUG").is_some() {
                        let sizes: Vec<usize> = blocks.iter().map(|b| b.forms.len()).collect();
                        eprintln!("hybrid ok={} d={d} blocks={} k={k} maxform={} t={:.6}", hr.is_ok(), blocks.len(), sizes.iter().max().unwrap_or(&0), t0.elapsed().as_secs_f64());
                    }
                    match hr {
                        Ok(h) => {
                            stats.hybrid += 1;
                            stats.dim = stats.dim.max(d);
                            stats.blocks += blocks.len();
                            return Some(h.value());
                        }
                        Err(e) => {
                            stats.hybrid_fail += 1;
                            Err(e)
                        }
                    }
                }
                r => r,
            };
            match res {
                Ok(res) => {
                    stats.dim = stats.dim.max(d);
                    stats.blocks += blocks.len();
                    stats.states += res.result.states;
                    Some(res.result.value)
                }
                Err(Gf2Error::StateBudget) => {
                    stats.branches += 1;
                    let mut total = 0u128;
                    for (e, p) in branch(n, &eqs, blocks, &x0) {
                        total = total.checked_add(count_rec(n, e, p, max_states, stats)?)?;
                    }
                    Some(total)
                }
                Err(e) => {
                    if std::env::var_os("COMP_DEBUG").is_some() {
                        eprintln!("contract error {e:?} d={d} blocks={}", blocks.len());
                    }
                    None
                }
            }
        }
    }
}

/// Exact count. Contraction (T271.2) where it fits `max_states`, otherwise branching (V28 Thm 5.13).
pub fn count(inst: &Instance, max_states: usize) -> Option<(u128, Stats)> {
    let (eqs, pending) = start(inst);
    let mut stats = Stats::default();
    count_rec(inst.vars as usize, eqs, pending, max_states, &mut stats).map(|c| (c, stats))
}

/// V28 Thm 5.23 (core reduction), greedy split with a sufficient O(forms) independence test.
/// An option of a block is an affine hyperplane m.t = c of its local space contained in its
/// support. It is independent of the forms of all other core blocks and of the options already
/// moved when its linear part has a coordinate that none of those uses (private coordinate,
/// C25). The exact span test (first version) cost O(B^2) per node and was slower than branching
/// (run8, 2026-12-25). Returns (K, R with (block, m, c)).
fn core_split(blocks: &[Block]) -> (Vec<usize>, Vec<(usize, usize, bool)>) {
    let support: Vec<u128> = blocks.iter().map(|b| b.forms.iter().fold(0, |a, f| a | f)).collect();
    let mut cnt = [0u32; 128];
    for &sp in &support {
        (0..128).filter(|i| sp >> i & 1 == 1).for_each(|i| cnt[i] += 1);
    }
    let mut used = 0u128; // coordinates of moved options
    let mut in_k = vec![true; blocks.len()];
    let mut r: Vec<(usize, usize, bool)> = Vec::new();
    loop {
        let mut moved = false;
        for j in 0..blocks.len() {
            if !in_k[j] {
                continue;
            }
            // coordinates no other core block and no moved option touches
            let private = (0..128).filter(|&i| support[j] >> i & 1 == 1 && cnt[i] == 1 && used >> i & 1 == 0).fold(0u128, |a, i| a | 1 << i);
            if private == 0 {
                continue;
            }
            let b = &blocks[j];
            let pick = (1..1usize << b.vars.len()).flat_map(|m| [(m, false), (m, true)]).find(|&(m, c)| {
                lin(b, m) & private != 0 && (0..b.sup.len()).all(|t| b.sup[t] || ((m & t).count_ones() & 1 == 1) != c)
            });
            if let Some((m, c)) = pick {
                in_k[j] = false;
                (0..128).filter(|i| support[j] >> i & 1 == 1).for_each(|i| cnt[i] -= 1);
                used |= lin(b, m);
                r.push((j, m, c));
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
    ((0..blocks.len()).filter(|&i| in_k[i]).collect(), r)
}

fn lin(b: &Block, m: usize) -> u128 {
    (0..b.forms.len()).filter(|i| m >> i & 1 == 1).fold(0, |a, i| a ^ b.forms[i])
}

/// Largest syndrome dimension k = d_D for the dual decision (bitmaps of 2^k bits per block).
pub const MAX_DUAL_DIM: usize = 16;

/// V28 Thm 6.3 + Thm 6.8: stack the block forms into K (R x d), take H with ker H = im K (rows =
/// left null space of K, k = R - rank K). A choice u_j in sup_j per block is consistent iff
/// sum_j H_j u_j = 0. Reachable sets R_j = R_{j-1} + H_j sup_j decide; backward lifting picks the
/// u_j. Returns None when k > MAX_DUAL_DIM, Some(None) for UNSAT, Some(Some(u)) with the local
/// values per block.
fn dual_choices(blocks: &[Block]) -> Option<Option<Vec<usize>>> {
    let rows: Vec<u128> = blocks.iter().flat_map(|b| b.forms.iter().copied()).collect();
    let big = rows.len();
    if big > 128 {
        return None;
    }
    // eliminate [K | I]; zero K-parts give left null vectors
    let mut m: Vec<(u128, u128)> = rows.iter().enumerate().map(|(i, &r)| (r, 1u128 << i)).collect();
    let mut rank = 0;
    for bit in 0..128 {
        let Some(i) = (rank..m.len()).find(|&i| m[i].0 >> bit & 1 == 1) else { continue };
        m.swap(rank, i);
        let p = m[rank];
        for (k, r) in m.iter_mut().enumerate() {
            if k != rank && r.0 >> bit & 1 == 1 {
                r.0 ^= p.0;
                r.1 ^= p.1;
            }
        }
        rank += 1;
    }
    let null: Vec<u128> = m[rank..].iter().map(|r| r.1).collect();
    let k = null.len();
    if k > MAX_DUAL_DIM {
        return None;
    }
    let col = |rho: usize| null.iter().enumerate().fold(0usize, |a, (i, y)| a | ((y >> rho & 1) as usize) << i);
    let mut off = 0;
    let syn: Vec<Vec<(usize, usize)>> = blocks
        .iter()
        .map(|b| {
            let r = b.forms.len();
            let cols: Vec<usize> = (0..r).map(|q| col(off + q)).collect();
            off += r;
            (0..b.sup.len())
                .filter(|&u| b.sup[u])
                .map(|u| (u, (0..r).filter(|q| u >> q & 1 == 1).fold(0, |a, q| a ^ cols[q])))
                .collect()
        })
        .collect();
    let size = 1usize << k;
    let mut layers: Vec<Vec<bool>> = Vec::with_capacity(blocks.len() + 1);
    let mut cur = vec![false; size];
    cur[0] = true;
    for opts in &syn {
        let mut next = vec![false; size];
        for i in (0..size).filter(|&i| cur[i]) {
            for &(_, sv) in opts {
                next[i ^ sv] = true;
            }
        }
        layers.push(std::mem::replace(&mut cur, next));
    }
    if !cur[0] {
        return Some(None);
    }
    let mut t = 0usize;
    let mut u = vec![0usize; blocks.len()];
    for j in (0..blocks.len()).rev() {
        let &(uj, sv) = syn[j].iter().find(|&&(_, sv)| layers[j][t ^ sv]).expect("reachable");
        u[j] = uj;
        t ^= sv;
    }
    Some(Some(u))
}

fn solve_rec(n: usize, mut eqs: Vec<Row>, pending: Vec<Constraint>, stats: &mut Stats, core: bool) -> Option<Option<Vec<bool>>> {
    if stats.branches > MAX_BRANCHES {
        return None;
    }
    match reduce(n, &mut eqs, pending, stats)? {
        Reduced::Unsat => Some(None),
        Reduced::Open { x0, blocks, .. } if blocks.is_empty() => Some(Some(x0)),
        Reduced::Open { x0, blocks, .. } => {
            let (k, r) = if core { core_split(&blocks) } else { ((0..blocks.len()).collect(), Vec::new()) };
            if !r.is_empty() {
                // V28 Thm 5.23: SAT(F) iff SAT(core); a core witness lifts by one elimination
                stats.core += r.len();
                let core_cs: Vec<Constraint> = k.iter().map(|&i| blocks[i].c.clone()).collect();
                let Some(x) = solve_rec(n, eqs.clone(), core_cs, stats, core)? else { return Some(None) };
                let mut lift = eqs;
                for &i in &k {
                    for &v in &blocks[i].vars {
                        lift.push(row(n, &[v], x[v as usize]));
                    }
                }
                for (i, m, c) in r {
                    let vs: Vec<u32> = (0..blocks[i].vars.len()).filter(|b| m >> b & 1 == 1).map(|b| blocks[i].vars[b]).collect();
                    let rhs = vs.iter().fold(c, |a, &v| a ^ x0[v as usize]);
                    lift.push(row(n, &vs, rhs));
                }
                return match reduce(n, &mut lift, Vec::new(), stats)? {
                    Reduced::Open { x0, .. } => Some(Some(x0)),
                    Reduced::Unsat => unreachable!("V28 Lemma 5.22: independent options are consistent"),
                };
            }
            if let Some(r) = (!off("dual")).then(|| dual_choices(&blocks)).flatten() {
                stats.dual += 1;
                let Some(u) = r else { return Some(None) };
                // local values t_b = u_j bit b, i.e. x_{vars[b]} = x0 + bit
                let mut lift = eqs;
                for (b, &uj) in blocks.iter().zip(&u) {
                    for (q, &v) in b.vars.iter().enumerate() {
                        lift.push(row(n, &[v], x0[v as usize] ^ (uj >> q & 1 == 1)));
                    }
                }
                return match reduce(n, &mut lift, Vec::new(), stats)? {
                    Reduced::Open { x0, .. } => Some(Some(x0)),
                    Reduced::Unsat => unreachable!("V28 Thm 6.3: zero syndrome sum lies in im K"),
                };
            }
            stats.branches += 1;
            for (e, p) in branch(n, &eqs, blocks, &x0) {
                if let Some(x) = solve_rec(n, e, p, stats, core)? {
                    return Some(Some(x));
                }
            }
            Some(None)
        }
    }
}

/// Exact decision with witness by depth-first branching (V28 Thm 5.13), polynomial space.
/// Some(None) = UNSAT; None = outside the representation.
pub fn solve(inst: &Instance) -> Option<(Option<Vec<bool>>, Stats)> {
    solve_with(inst, !off("core"))
}

/// As `solve`, with core reduction (V28 Thm 5.23) chosen explicitly.
pub fn solve_with(inst: &Instance, core: bool) -> Option<(Option<Vec<bool>>, Stats)> {
    let (eqs, pending) = start(inst);
    let mut stats = Stats::default();
    let r = solve_rec(inst.vars as usize, eqs, pending, &mut stats, core)?;
    if let Some(x) = &r {
        assert!(inst.check(x), "compensate witness fails check");
    }
    Some((r, stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_cancellation_example() {
        // V28 Thm 5.15 example: not(x and y) and not(!x and !y) gives x + y = 1 without branching
        let inst = Instance { vars: 3, constraints: vec![Constraint::Clause(vec![(0, false), (1, false)]), Constraint::Clause(vec![(0, true), (1, true)])] };
        let (c, st) = count(&inst, 1 << 10).unwrap();
        assert_eq!((c, st.phase, st.blocks), (4, 1, 0));
    }


    #[test]
    fn dual_decision_agrees_with_brute_force() {
        let mut s = 0x2545f4914f6cdd1du64;
        let mut rnd = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s % m
        };
        let (mut decided, mut unsat) = (0, 0);
        for _ in 0..3000 {
            let n = 4 + rnd(9) as u32;
            let cs: Vec<Constraint> = (0..2 + rnd(6 * n as u64))
                .map(|_| {
                    let mut v: Vec<u32> = (0..3).map(|_| rnd(n as u64) as u32).collect();
                    v.sort_unstable();
                    v.dedup();
                    if rnd(3) == 0 { Constraint::ExactOne(v) } else { Constraint::Clause(v.iter().map(|&x| (x, rnd(2) == 1)).collect()) }
                })
                .collect();
            let inst = Instance { vars: n, constraints: cs };
            let brute = (0u64..1 << n).any(|b| inst.check(&(0..n).map(|i| b >> i & 1 == 1).collect::<Vec<_>>()));
            let (mut eqs, pending) = start(&inst);
            let Some(Reduced::Open { x0, blocks, .. }) = reduce(n as usize, &mut eqs, pending, &mut Stats::default()) else { continue };
            if blocks.is_empty() {
                continue;
            }
            let Some(r) = dual_choices(&blocks) else { continue };
            decided += 1;
            assert_eq!(r.is_some(), brute, "{inst:?}");
            match r {
                None => unsat += 1,
                Some(u) => {
                    for (b, &uj) in blocks.iter().zip(&u) {
                        assert!(b.sup[uj]);
                        for (q, &v) in b.vars.iter().enumerate() {
                            eqs.push(row(n as usize, &[v], x0[v as usize] ^ (uj >> q & 1 == 1)));
                        }
                    }
                    let Some(Reduced::Open { x0, .. }) = reduce(n as usize, &mut eqs, Vec::new(), &mut Stats::default()) else { panic!("lift inconsistent {inst:?}") };
                    assert!(inst.check(&x0), "{inst:?}");
                }
            }
        }
        eprintln!("dual decided {decided} unsat {unsat}");
        // anomaly 2026-12-25: in this family no UNSAT instance survives reduce with blocks left (unsat = 0)
        assert!(decided > 500, "decided {decided} unsat {unsat}");
    }


    /// Probe for the C39 anomaly: do UNSAT instances survive reduce with blocks left?
    /// cargo test --release --lib hull_probe -- --ignored --nocapture
    #[test]
    #[ignore]
    fn hull_probe() {
        let mut s = 0x51ed2701a3b4c5d7u64;
        let mut rnd = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s % m
        };
        for n in [12u32, 14, 16, 18] {
            let (mut unsat, mut survive, mut total) = (0, 0, 0);
            for _ in 0..300 {
                let m = (n as u64 * 6 + rnd(n as u64 * 4)) / 10; // around the positive 1-in-3 threshold
                let cs: Vec<Constraint> = (0..m)
                    .map(|_| {
                        let mut v: Vec<u32> = Vec::new();
                        while v.len() < 3 {
                            let x = rnd(n as u64) as u32;
                            if !v.contains(&x) { v.push(x) }
                        }
                        Constraint::ExactOne(v)
                    })
                    .collect();
                let inst = Instance { vars: n, constraints: cs };
                total += 1;
                let sat = (0u64..1 << n).any(|b| inst.check(&(0..n).map(|i| b >> i & 1 == 1).collect::<Vec<_>>()));
                if sat { continue }
                unsat += 1;
                let (mut eqs, pending) = start(&inst);
                if let Some(Reduced::Open { blocks, .. }) = reduce(n as usize, &mut eqs, pending, &mut Stats::default()) {
                    if !blocks.is_empty() { survive += 1 }
                }
            }
            eprintln!("n {n}: total {total} unsat {unsat} unsat-surviving-reduce {survive}");
        }
    }

    #[test]
    fn agrees_with_brute_force() {
        let mut s = 0x9e3779b97f4a7c15u64;
        let mut rnd = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s % m
        };
        let (mut done, mut absorbed, mut branched, mut phase, mut core, mut hybrid, mut dual) = (0, 0, 0, 0, 0, 0, 0);
        for _ in 0..2000 {
            let n = 3 + rnd(10) as u32;
            let mut cs = Vec::new();
            for _ in 0..1 + rnd(2 * n as u64) {
                let k = 1 + rnd(3) as usize;
                let mut v: Vec<u32> = (0..k).map(|_| rnd(n as u64) as u32).collect();
                v.sort_unstable();
                v.dedup();
                cs.push(match rnd(3) {
                    0 => Constraint::Xor(v, rnd(2) == 1),
                    1 => Constraint::ExactOne(v),
                    _ => Constraint::Clause(v.iter().map(|&x| (x, rnd(2) == 1)).collect()),
                });
            }
            let inst = Instance { vars: n, constraints: cs };
            let brute = (0u64..1 << n)
                .filter(|b| inst.check(&(0..n).map(|i| b >> i & 1 == 1).collect::<Vec<_>>()))
                .count() as u128;
            // tiny budget forces the branching path on a share of the instances
            for budget in [1usize << 20, 2] {
                if let Some((c, st)) = count(&inst, budget) {
                    assert_eq!(c, brute, "{inst:?}");
                    done += 1;
                    absorbed += st.absorbed;
                    branched += st.branches;
                    phase += st.phase;
                    hybrid += st.hybrid;
                }
            }
            if let Some((x, _)) = solve(&inst) {
                assert_eq!(x.is_some(), brute > 0, "{inst:?}");
            }
            if let Some((x, st)) = solve_with(&inst, true) {
                assert_eq!(x.is_some(), brute > 0, "{inst:?}");
                core += st.core;
                dual += st.dual;
            }
        }
        assert!(done > 3800 && absorbed > 0 && branched > 0 && phase > 0, "done {done} absorbed {absorbed} branched {branched} phase {phase}");
        assert!(core > 0, "core reduction (V28 Thm 5.23) never applied");
        assert!(dual > 0, "dual decision (V28 Thm 6.8) never applied");
        eprintln!("hybrid finished {hybrid} counts, dual decisions {dual}, core {core}");
    }
}
