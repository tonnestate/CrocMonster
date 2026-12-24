//! Q11-T6 measurement: constraint answers from the RustedDuck factor kernel
//! (`crocmonster::constraint`) against a DPLL baseline with unit propagation.
//! Usage: cargo run --release --example constraint -- [timeout_s]
//! Baseline is weak on purpose-free grounds only: no CDCL solver is available
//! here (see ledger/q11_t6_constraint_prereg.md).

use crocmonster::constraint::{Answer, Constraint, Instance};
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn below(&mut self, m: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % m as u64) as u32
    }
}

/// Random 3-regular multigraph without self-loops (configuration model).
fn cubic(nodes: u32, rng: &mut Rng) -> Vec<(u32, u32)> {
    'retry: loop {
        let mut stubs: Vec<u32> = (0..nodes).flat_map(|v| [v, v, v]).collect();
        let mut edges = Vec::new();
        while !stubs.is_empty() {
            let a = stubs.swap_remove(rng.below(stubs.len() as u32) as usize);
            let b = stubs.swap_remove(rng.below(stubs.len() as u32) as usize);
            if a == b {
                continue 'retry;
            }
            edges.push((a, b));
        }
        return edges;
    }
}

fn tseitin(nodes: u32, odd: bool, rng: &mut Rng) -> Instance {
    let edges = cubic(nodes, rng);
    let mut inc = vec![Vec::new(); nodes as usize];
    for (e, &(a, b)) in edges.iter().enumerate() {
        inc[a as usize].push(e as u32);
        inc[b as usize].push(e as u32);
    }
    let constraints = inc
        .into_iter()
        .enumerate()
        .map(|(v, es)| Constraint::Xor(es, odd && v == 0))
        .collect();
    Instance { vars: edges.len() as u32, constraints }
}

fn one_in_three(vars: u32, m: u32, rng: &mut Rng) -> Vec<Constraint> {
    (0..m)
        .map(|_| {
            let mut v = vec![rng.below(vars)];
            while v.len() < 3 {
                let x = rng.below(vars);
                if !v.contains(&x) {
                    v.push(x);
                }
            }
            Constraint::ExactOne(v)
        })
        .collect()
}

/// CNF clauses (literal = ±(var+1)) of the same constraints.
fn cnf(inst: &Instance) -> Vec<Vec<i32>> {
    let lit = |v: u32, pos: bool| if pos { v as i32 + 1 } else { -(v as i32 + 1) };
    let mut out = Vec::new();
    for c in &inst.constraints {
        match c {
            Constraint::ExactOne(v) => {
                out.push(v.iter().map(|&x| lit(x, true)).collect());
                for i in 0..v.len() {
                    for j in i + 1..v.len() {
                        out.push(vec![lit(v[i], false), lit(v[j], false)]);
                    }
                }
            }
            Constraint::Xor(v, p) => {
                // forbid every assignment with the wrong parity
                for bits in 0u32..1 << v.len() {
                    if (bits.count_ones() % 2 == 1) != *p {
                        out.push(v.iter().enumerate().map(|(j, &x)| lit(x, bits >> j & 1 == 0)).collect());
                    }
                }
            }
            Constraint::Clause(l) => out.push(l.iter().map(|&(x, s)| lit(x, s)).collect()),
        }
    }
    out
}

/// DPLL with unit propagation; returns Some(model) / None, or Err on timeout.
fn dpll(n: usize, cls: &[Vec<i32>], deadline: Instant, nodes: &mut u64) -> Result<Option<Vec<bool>>, ()> {
    fn val(a: &[i8], l: i32) -> i8 {
        let v = a[l.unsigned_abs() as usize - 1];
        if l > 0 { v } else { -v }
    }
    fn go(a: &mut Vec<i8>, cls: &[Vec<i32>], dl: Instant, nodes: &mut u64) -> Result<bool, ()> {
        *nodes += 1;
        if *nodes % 1024 == 0 && Instant::now() > dl {
            return Err(());
        }
        let mut trail = Vec::new();
        loop {
            let mut unit = None;
            let mut open = None;
            for c in cls {
                let mut free = None;
                let mut nfree = 0;
                let mut sat = false;
                for &l in c {
                    match val(a, l) {
                        1 => { sat = true; break; }
                        0 => { nfree += 1; free = Some(l); }
                        _ => {}
                    }
                }
                if sat { continue; }
                if nfree == 0 {
                    for v in trail { a[v] = 0; }
                    return Ok(false);
                }
                if nfree == 1 { unit = free; break; }
                if open.is_none() { open = free; }
            }
            match (unit, open) {
                (Some(l), _) => {
                    let v = l.unsigned_abs() as usize - 1;
                    a[v] = if l > 0 { 1 } else { -1 };
                    trail.push(v);
                }
                (None, None) => return Ok(true),
                (None, Some(l)) => {
                    let v = l.unsigned_abs() as usize - 1;
                    for s in [1i8, -1] {
                        a[v] = if l > 0 { s } else { -s };
                        if go(a, cls, dl, nodes)? { return Ok(true); }
                    }
                    a[v] = 0;
                    for t in trail { a[t] = 0; }
                    return Ok(false);
                }
            }
        }
    }
    let mut a = vec![0i8; n];
    Ok(go(&mut a, cls, deadline, nodes)?.then(|| a.iter().map(|&v| v == 1).collect()))
}

fn run(family: &str, size: u32, seed: u64, inst: &Instance, timeout: f64) {
    let t = Instant::now();
    let kernel = inst.solve().expect("kernel");
    let tk = t.elapsed().as_secs_f64();
    let (ka, work) = kernel;
    let kname = match &ka {
        Answer::Sat(x) => { assert!(inst.check(x)); "SAT" }
        Answer::Unsat => "UNSAT",
    };
    let cls = cnf(inst);
    let t = Instant::now();
    let mut nodes = 0;
    let base = dpll(inst.vars as usize, &cls, t + std::time::Duration::from_secs_f64(timeout), &mut nodes);
    let tb = t.elapsed().as_secs_f64();
    let bname = match &base {
        Ok(Some(x)) => { assert!(inst.check(x), "baseline model fails check"); "SAT" }
        Ok(None) => "UNSAT",
        Err(()) => "TIMEOUT",
    };
    if bname != "TIMEOUT" {
        assert_eq!(kname, bname, "{family} {size} {seed}: answers differ");
    }
    println!(
        "{family}\t{size}\t{seed}\tvars={}\tcons={}\tkernel={kname}\t{tk:.4}s\tcalls={}\tdpll={bname}\t{tb:.4}s\tnodes={nodes}",
        inst.vars, inst.constraints.len(), work.kernel_calls
    );
}

fn main() {
    let timeout: f64 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(60.0);
    for &n in &[20u32, 40, 60, 80, 120] {
        for seed in 1..=3u64 {
            let mut r = Rng(seed * 7919 + n as u64);
            run("tseitin-unsat", n, seed, &tseitin(n, true, &mut r), timeout);
            let mut r = Rng(seed * 7919 + n as u64);
            run("tseitin-sat", n, seed, &tseitin(n, false, &mut r), timeout);
            let mut r = Rng(seed * 104729 + n as u64);
            let mut inst = tseitin(n, false, &mut r);
            let extra = (inst.vars / 20).max(1);
            inst.constraints.extend(one_in_three(inst.vars, extra, &mut r));
            run("mixed", n, seed, &inst, timeout);
        }
    }
    for &n in &[20u32, 40, 60, 80, 100] {
        for seed in 1..=3u64 {
            let mut r = Rng(seed * 31337 + n as u64);
            let inst = Instance { vars: n, constraints: one_in_three(n, n * 6 / 10, &mut r) };
            run("1in3-0.6", n, seed, &inst, timeout);
        }
    }
}
