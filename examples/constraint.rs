//! Q11-T6 measurement: constraint answers from the RustedDuck factor kernel
//! (`crocmonster::constraint`) against a DPLL baseline with unit propagation.
//! Usage: cargo run --release --example constraint -- [timeout_s]
//! Baseline is weak on purpose-free grounds only: no CDCL solver is available
//! here (see ledger/q11_t6_constraint_prereg.md).

use crocmonster::constraint::{Answer, Constraint, Instance};
use crocmonster::select;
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

/// PNP T138 gadget: Exact-One encoding of random 3-SAT with n variables and m clauses.
/// Clause l1|l2|l3 -> E(s1,s2,s3), E(s_i, not l_i, w_i); E(x, xbar, f); E(t,f,g), E(t,f,h), E(t,g,h).
fn t138(n: u32, m: u32, rng: &mut Rng) -> Instance {
    let (t, f, g, h) = (2 * n, 2 * n + 1, 2 * n + 2, 2 * n + 3);
    let mut cs = vec![Constraint::ExactOne(vec![t, f, g]), Constraint::ExactOne(vec![t, f, h]), Constraint::ExactOne(vec![t, g, h])];
    cs.extend((0..n).map(|i| Constraint::ExactOne(vec![i, n + i, f])));
    let mut next = 2 * n + 4;
    for _ in 0..m {
        let s: Vec<u32> = (0..3).map(|k| next + k).collect();
        next += 3;
        cs.push(Constraint::ExactOne(s.clone()));
        for &si in &s {
            let x = rng.below(n);
            let neg = if rng.below(2) == 1 { n + x } else { x }; // literal x (neg = xbar) or xbar (neg = x)
            cs.push(Constraint::ExactOne(vec![si, neg, next]));
            next += 1;
        }
    }
    Instance { vars: next, constraints: cs }
}

fn run(family: &str, size: u32, seed: u64, inst: &Instance, timeout: f64) {
    // ONLY=fam1,fam2 restricts a measurement to those families
    if std::env::var("ONLY").is_ok_and(|o| !o.split(',').any(|f| f == family)) {
        return;
    }
    let t = Instant::now();
    eprintln!("{family} {size} {seed} kernel-solve");
    // the RustedDuck kernel exhausts memory on horn3 n >= 60 (16 GB observed 2026-12-24): skip it there
    let skip = (family == "horn3" && size > 40) || family.starts_with("x1-3sat") || (family.starts_with("php") && size > 6);
    let kernel = (!skip).then(|| inst.solve().expect("kernel"));
    let tk = t.elapsed().as_secs_f64();
    let calls = kernel.as_ref().map_or(0, |k| k.1.kernel_calls);
    let kname = match kernel.as_ref().map(|k| &k.0) {
        Some(Answer::Sat(x)) => { assert!(inst.check(x)); "SAT" }
        Some(Answer::Unsat) => "UNSAT",
        None => "SKIP",
    };
    let t = Instant::now();
    eprintln!("{family} {size} {seed} select");
    let (sa, route) = select::solve(inst);
    let ts = t.elapsed().as_secs_f64();
    if let Answer::Sat(x) = &sa { assert!(inst.check(x)); }
    let sname = if matches!(sa, Answer::Sat(_)) { "SAT" } else { "UNSAT" };
    if !skip { assert_eq!(sname, kname, "{family} {size} {seed}: select differs"); }
    let cls = cnf(inst);
    let t = Instant::now();
    let mut nodes = 0;
    eprintln!("{family} {size} {seed} dpll");
    let base = dpll(inst.vars as usize, &cls, t + std::time::Duration::from_secs_f64(timeout), &mut nodes);
    let tb = t.elapsed().as_secs_f64();
    let bname = match &base {
        Ok(Some(x)) => { assert!(inst.check(x), "baseline model fails check"); "SAT" }
        Ok(None) => "UNSAT",
        Err(()) => "TIMEOUT",
    };
    if bname != "TIMEOUT" {
        assert_eq!(sname, bname, "{family} {size} {seed}: answers differ");
    }
    // counting: kernel vs defect compensation (T269/T271)
    let t = Instant::now();
    eprintln!("{family} {size} {seed} kernel-count");
    let kc = if skip { Err(rustedduck::Error::Overflow) } else { inst.count() };
    let tkc = t.elapsed().as_secs_f64();
    let t = Instant::now();
    eprintln!("{family} {size} {seed} comp-count");
    // same gate as select::count: compensation only with a parity part (clause-only branching measured slow)
    let parity = std::env::var_os("COMP_ALL").is_some() || inst.constraints.iter().any(|c| !matches!(c, Constraint::Clause(_)));
    let pc = parity.then(|| crocmonster::compensate::count(inst, std::env::var("COMP_STATES").ok().and_then(|v| v.parse().ok()).unwrap_or(1 << 10))).flatten();
    let tpc = t.elapsed().as_secs_f64();
    if let (Ok(a), Some((b, _))) = (&kc, &pc) {
        assert_eq!(a, b, "{family} {size} {seed}: counts differ");
    }
    let t = Instant::now();
    eprintln!("{family} {size} {seed} comp-solve");
    let ps = crocmonster::compensate::solve(inst);
    let tps = t.elapsed().as_secs_f64();
    if let Some((x, _)) = &ps {
        assert_eq!(x.is_some(), sname == "SAT", "{family} {size} {seed}: compensate solve differs");
    }
    let pss = ps.map_or("NONE".to_string(), |(x, st)| format!("{} br={} core={} dual={}", if x.is_some() { "SAT" } else { "UNSAT" }, st.branches, st.core, st.dual));
    let kcs = kc.map_or("ERR".to_string(), |c| c.to_string());
    let pcs = pc.map_or("NONE".to_string(), |(c, st)| format!("{c} dim={} abs={} blk={} st={} hyb={}", st.dim, st.absorbed, st.blocks, st.states, st.hybrid));
    println!(
        "{family}\t{size}\t{seed}\tvars={}\tcons={}\tkernel={kname}\t{tk:.4}s\tcalls={}\tselect={route:?}\t{ts:.6}s\tdpll={bname}\t{tb:.4}s\tnodes={nodes}\tkcount={kcs}\t{tkc:.4}s\tcomp={pcs}\t{tpc:.6}s\tcsolve={pss}\t{tps:.6}s",
        inst.vars, inst.constraints.len(), calls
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
    for &n in &[20u32, 40, 60, 80, 120] {
        for seed in 1..=3u64 {
            // random 2-SAT at clause ratio 1.0 (near the threshold)
            let mut r = Rng(seed * 65537 + n as u64);
            let cs = (0..n).map(|_| { let a = r.below(n); let mut b = r.below(n); while b == a { b = r.below(n) }
                Constraint::Clause(vec![(a, r.below(2) == 1), (b, r.below(2) == 1)]) }).collect();
            run("2sat-1.0", n, seed, &Instance { vars: n, constraints: cs }, timeout);
            // random Horn-3 (one positive literal) plus n/10 positive units
            let mut r = Rng(seed * 2654435761 + n as u64);
            let mut cs: Vec<Constraint> = (0..2 * n).map(|_| { let mut v = vec![r.below(n)]; while v.len() < 3 { let x = r.below(n); if !v.contains(&x) { v.push(x) } }
                Constraint::Clause(v.iter().enumerate().map(|(j, &x)| (x, j == 0)).collect()) }).collect();
            cs.extend((0..(n / 10).max(1)).map(|_| Constraint::Clause(vec![(r.below(n), true)])));
            run("horn3", n, seed, &Instance { vars: n, constraints: cs }, timeout);
        }
    }
    for &n in &[20u32, 40, 60, 80, 100] {
        for seed in 1..=3u64 {
            let mut r = Rng(seed * 31337 + n as u64);
            let inst = Instance { vars: n, constraints: one_in_three(n, n * 6 / 10, &mut r) };
            run("1in3-0.6", n, seed, &inst, timeout);
            // positive exact-one where every variable occurs exactly three times (V28 Prop 5.7 class)
            let mut r = Rng(seed * 92821 + n as u64);
            let mut pool: Vec<u32> = (0..n).flat_map(|v| [v, v, v]).collect();
            let mut cs = Vec::new();
            while pool.len() >= 3 {
                let mut v = Vec::new();
                for _ in 0..3 {
                    let i = r.below(pool.len() as u32) as usize;
                    let x = pool.swap_remove(i);
                    if !v.contains(&x) { v.push(x) }
                }
                cs.push(Constraint::ExactOne(v));
            }
            run("1in3-occ3", n, seed, &Instance { vars: n, constraints: cs }, timeout);
        }
    }
    // run18 (C55): pigeonhole PHP(n+1, n). php-eo: hole constraints exact-one with one slack (occurrence 2,
    // matching route); php-pair: the positive 1-in-3 pair encoding of P(K_{n+1}) (x_ih, x_jh, z) per pigeon pair and hole
    let phpn: Vec<u32> = std::env::var("PHPN").map_or(vec![4, 5, 6, 7, 8], |v| v.split(',').filter_map(|x| x.parse().ok()).collect());
    for &n in &phpn {
        let x = |i: u32, h: u32| i * n + h;
        let base = (n + 1) * n;
        let mut cs: Vec<Constraint> = (0..=n).map(|i| Constraint::ExactOne((0..n).map(|h| x(i, h)).collect())).collect();
        let eo: Vec<Constraint> = (0..n).map(|h| Constraint::ExactOne((0..=n).map(|i| x(i, h)).chain([base + h]).collect())).collect();
        let mut both = cs.clone();
        both.extend(eo);
        run("php-eo", n, 1, &Instance { vars: base + n, constraints: both }, timeout);
        let mut next = base;
        for h in 0..n {
            for i in 0..=n {
                for j in i + 1..=n {
                    cs.push(Constraint::ExactOne(vec![x(i, h), x(j, h), next]));
                    next += 1;
                }
            }
        }
        run("php-pair", n, 1, &Instance { vars: next, constraints: cs }, timeout);
    }
    // T138 family (Delta = 6, unsatisfiable w.h.p.): bounded-degree closure provably fails asymptotically
    // X1N=8,10 overrides the sizes (scaling runs)
    let x1n: Vec<u32> = std::env::var("X1N").map_or(vec![3, 4, 5, 6], |v| v.split(',').filter_map(|x| x.parse().ok()).collect());
    for &n in &x1n {
        for seed in 1..=3u64 {
            let mut r = Rng(seed * 15485863 + n as u64);
            run("x1-3sat-d6", n, seed, &t138(n, 6 * n, &mut r), timeout);
            // run17: the same plus arity-3 XORs over the x variables (search route is gated off by XOR)
            let mut r = Rng(seed * 15485863 + n as u64);
            let mut inst = t138(n, 6 * n, &mut r);
            for _ in 0..(n / 2).max(1) {
                let mut v = Vec::new();
                while v.len() < 3 { let x = r.below(n); if !v.contains(&x) { v.push(x) } }
                inst.constraints.push(Constraint::Xor(v, r.below(2) == 1));
            }
            run("x1-3sat-xor", n, seed, &inst, timeout);
        }
    }
}
