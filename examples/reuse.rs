//! Q3: decides before execution whether a CrocIR program is replaced by a
//! normal form rebuilt from stored probe results, then checks the decision.
//! Usage: cargo run --release --example reuse -- <new store dir>
//!        cargo run --release --example reuse -- reload <same store dir>
//! Synthetic workload (ledger q3_audit.md §4): 24 random programs, 4 fixed
//! inputs, v ∈ {1,2,3} variable inputs, 65536-bit vectors.

#[cfg(not(unix))]
fn main() {
    eprintln!("the store exists on Unix only so far");
}

#[cfg(unix)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    unix::run()
}

#[cfg(unix)]
mod unix {
    use crocmonster::ir::{input_digest, Builder, Class, Limits, Node, NormalForm, Program, Value};
    use crocmonster::store::Store;
    use crocmonster::BitVector;
    use std::hint::black_box;
    use std::time::Instant;

    const D: usize = 4;
    const WIDTH: usize = 65536;
    const WORDS: f64 = (WIDTH / 64) as f64;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let x = self.0;
            (x ^ (x >> 29)).wrapping_mul(0xbf58476d1ce4e5b9) ^ (x >> 32)
        }
        fn below(&mut self, m: usize) -> usize {
            (self.next() >> 11) as usize % m
        }
        fn bits(&mut self) -> BitVector {
            BitVector::from_words(WIDTH, (0..WIDTH / 64).map(|_| self.next()).collect()).unwrap()
        }
    }

    /// Same generator as the unit test in src/ir.rs.
    fn program(seed: u64, v: usize, n: usize, affine: bool) -> Program {
        let mut r = Rng(seed);
        let mut b = Builder::new(Limits { max_nodes: 100_000, max_total_bits: usize::MAX });
        let mut nodes: Vec<(Node, bool)> = vec![];
        for i in 0..D + v {
            nodes.push((b.input(WIDTH).unwrap(), i >= D));
        }
        for _ in 0..n {
            let (x, xv) = nodes[r.below(nodes.len())];
            let (y, yv) = nodes[r.below(nodes.len())];
            let node = if r.below(2) == 0 {
                (b.xor(x, y).unwrap(), xv || yv)
            } else if affine && xv && yv {
                let fixed: Vec<Node> = nodes.iter().filter(|n| !n.1).map(|n| n.0).collect();
                (b.and(x, fixed[r.below(fixed.len())]).unwrap(), true)
            } else {
                (b.and(x, y).unwrap(), xv || yv)
            };
            nodes.push(node);
        }
        let out = nodes.last().unwrap().0;
        let out = b.popcount(out).unwrap();
        b.finish(out).unwrap()
    }

    /// Chain of distinct operations for calibration (not a case program).
    fn chain(n: usize) -> Program {
        let mut b = Builder::new(Limits { max_nodes: 100_000, max_total_bits: usize::MAX });
        let (mut x, mut y) = (b.input(WIDTH).unwrap(), b.input(WIDTH).unwrap());
        for k in 0..n {
            let z = if k % 2 == 0 { b.xor(x, y) } else { b.and(x, y) }.unwrap();
            (x, y) = (y, z);
        }
        let out = b.popcount(y).unwrap();
        b.finish(out).unwrap()
    }

    fn median(reps: usize, mut f: impl FnMut()) -> f64 {
        let mut t: Vec<f64> = (0..reps)
            .map(|_| {
                let s = Instant::now();
                f();
                s.elapsed().as_secs_f64()
            })
            .collect();
        t.sort_by(f64::total_cmp);
        t[reps / 2]
    }

    fn bits(v: Value) -> BitVector {
        match v {
            Value::Bits(b) => b,
            Value::Count(_) => unreachable!("probes run the bit-vector program"),
        }
    }

    /// Least squares T = a·x + b.
    fn fit(points: &[(f64, f64)]) -> (f64, f64) {
        let n = points.len() as f64;
        let (sx, sy) = points.iter().fold((0.0, 0.0), |(a, b), (x, y)| (a + x, b + y));
        let sxx: f64 = points.iter().map(|(x, _)| x * x).sum();
        let sxy: f64 = points.iter().map(|(x, y)| x * y).sum();
        let a = (n * sxy - sx * sy) / (n * sxx - sx * sx);
        (a, (sy - a * sx) / n)
    }

    /// Per-word-op cost at `x` word-ops: log-linear between the calibration
    /// points `(word-ops, seconds)`, clamped at both ends.
    fn interp(points: &[(f64, f64)], x: f64) -> f64 {
        let per: Vec<(f64, f64)> = points.iter().map(|&(w, t)| (w.ln(), t / w)).collect();
        let lx = x.ln();
        if lx <= per[0].0 {
            return per[0].1;
        }
        for w in per.windows(2) {
            if lx <= w[1].0 {
                let f = (lx - w[0].0) / (w[1].0 - w[0].0);
                return w[0].1 + f * (w[1].1 - w[0].1);
            }
        }
        per[per.len() - 1].1
    }

    /// Operations of the normal form before probing, all masks nonzero.
    fn nf_ops(v: usize, affine: bool) -> usize {
        let p = 1usize << v;
        if affine {
            v + (v + 1) + v + v + 1
        } else {
            v + p + (p - v - 1) + (p - 1) + (p - 1) + 1
        }
    }

    struct Case {
        v: usize,
        n: usize,
        flavour_affine: bool,
        seed: u64,
    }

    fn cases() -> Vec<Case> {
        let mut out = vec![];
        for flavour_affine in [true, false] {
            for v in 1..=3 {
                for n in [16, 64, 256, 1024] {
                    let base = if std::env::var_os("HOLDOUT").is_some() { 0x9E37_79B9 } else { 0x5133 };
                    let seed = base + (v * 10_000 + n * 2 + flavour_affine as usize) as u64;
                    out.push(Case { v, n, flavour_affine, seed });
                }
            }
        }
        out
    }

    fn template(c: &Case) -> Vec<BitVector> {
        let mut r = Rng(c.seed ^ 0xF1);
        (0..D + c.v).map(|_| r.bits()).collect()
    }

    fn mask_digest(nf: &NormalForm) -> String {
        let d = input_digest(nf.masks());
        d[..6].iter().map(|b| format!("{b:02x}")).collect()
    }

    pub fn run() -> Result<(), Box<dyn std::error::Error>> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        match args.as_slice() {
            [mode, dir] if mode == "reload" => reload(dir),
            [dir] => measure(dir),
            _ => Err("usage: reuse <new store dir> | reuse reload <store dir>".into()),
        }
    }

    /// P19: rebuilds every normal form from the store without running a program.
    fn reload(dir: &str) -> Result<(), Box<dyn std::error::Error>> {
        let mut store = Store::open(format!("{dir}/croc.db"))?;
        let mut ok = 0;
        for c in cases() {
            let p = program(c.seed, c.v, c.n, c.flavour_affine);
            let flags: Vec<bool> = (0..D + c.v).map(|i| i >= D).collect();
            let affine = p.classify(&flags)? <= Class::Affine;
            let (bits_p, popcount) = p.split_popcount();
            let var: Vec<usize> = (D..D + c.v).collect();
            let t = template(&c);
            let start = Instant::now();
            let mut probes = vec![];
            for set in NormalForm::probe_sets(c.v, affine) {
                let point = NormalForm::probe_point(&t, &var, set);
                let receipt = store.lookup(&bits_p.hash(), &input_digest(&point))?.ok_or("probe missing")?;
                probes.push(bits(store.load(&receipt)?.ok_or("result missing")?));
            }
            let nf = NormalForm::from_probes(&probes, c.v, affine, popcount)?;
            let took = start.elapsed().as_secs_f64();
            let mut r = Rng(c.seed ^ 0x77);
            let q: Vec<BitVector> = (0..c.v).map(|_| r.bits()).collect();
            let mut full = t.clone();
            full[D..].clone_from_slice(&q);
            let exact = nf.eval(&q)? == p.run(&full)?;
            ok += exact as usize;
            println!(
                "reload v={} n={} {} masks={} digest={} rebuild={:.1}us runs=0 exact={exact}",
                c.v,
                c.n,
                if c.flavour_affine { "aff" } else { "gen" },
                nf.masks().len(),
                mask_digest(&nf),
                took * 1e6
            );
        }
        println!("reload exact {ok}/24, program executions 0");
        Ok(())
    }

    fn measure(dir: &str) -> Result<(), Box<dyn std::error::Error>> {
        std::fs::create_dir_all(dir)?;
        let mut store = Store::open(format!("{dir}/croc.db"))?;

        // Calibration on chains, not on case programs.
        let mut r = Rng(0xCA1);
        let ins = [r.bits(), r.bits()];
        let mut fused_pts = vec![];
        let mut interp_pts = vec![];
        for n in [24, 96, 384, 1536] {
            let p = chain(n);
            let ops = p.len() as f64 * WORDS;
            fused_pts.push((ops, median(15, || drop(black_box(p.run_fused(&ins).unwrap())))));
            interp_pts.push((ops, median(7, || drop(black_box(p.run(&ins).unwrap())))));
        }
        // Run 1 form (falsified, P16): linear fit. Run 2 form (P16'): per-word-op
        // cost interpolated log-linearly in ops between calibration points.
        let (t_op, c_f) = fit(&fused_pts);
        let (t_iop, c_i) = fit(&interp_pts);
        let fused_t = |ops: usize| interp(&fused_pts, ops as f64 * WORDS) * ops as f64 * WORDS;
        let interp_t = |ops: usize| interp(&interp_pts, ops as f64 * WORDS) * ops as f64 * WORDS;
        let cal = chain(64);
        let (cal_bits, _) = cal.split_popcount();
        let mut store_cost = vec![];
        for _ in 0..9 {
            let pts = [r.bits(), r.bits()];
            let s = Instant::now();
            store.execute(&cal_bits, &pts)?;
            let total = s.elapsed().as_secs_f64();
            store_cost.push(total - interp_t(cal_bits.len()));
        }
        store_cost.sort_by(f64::total_cmp);
        let c_store = store_cost[4];
        println!(
            "calibration: fused t_op={:.3}ns/word-op c={:.1}us; interpreter t_op={:.3}ns c={:.1}us; store write={:.1}us",
            t_op * 1e9,
            c_f * 1e6,
            t_iop * 1e9,
            c_i * 1e6,
            c_store * 1e6
        );
        for (f, i) in fused_pts.iter().zip(&interp_pts) {
            println!(
                "  calibration point {:8.0} word-ops: fused {:.3} ns, interpreter {:.3} ns per word-op",
                f.0,
                f.1 / f.0 * 1e9,
                i.1 / i.0 * 1e9
            );
        }
        println!("case            ops nf_ops | pred T_run T_nf F n_min pick | meas T_run T_nf T_int F n_min | exact masks digest");

        let (mut p15, mut p16_hits, mut p16_total, mut p17, mut p18_fast, mut p18_fast_n, mut p18_nmin, mut p18_nmin_n) =
            (0, 0, 0, 0, 0, 0, 0, 0);
        let mut p20 = (0, 0);
        let mut cls_ok = 0;
        for c in cases() {
            let p = program(c.seed, c.v, c.n, c.flavour_affine);
            let flags: Vec<bool> = (0..D + c.v).map(|i| i >= D).collect();
            let class = p.classify(&flags)?;
            let affine = class <= Class::Affine;
            if c.flavour_affine {
                cls_ok += affine as usize;
            }
            let probes_n = NormalForm::probe_sets(c.v, affine).len();
            let (bits_p, popcount) = p.split_popcount();

            // Prediction, before any execution of this program.
            let ops = p.len();
            let pred_run = fused_t(ops);
            let pred_nf = fused_t(nf_ops(c.v, affine));
            let mobius = if affine { c.v } else { c.v << c.v.saturating_sub(1) } as f64 * WORDS * t_op;
            let pred_f = probes_n as f64 * (interp_t(bits_p.len()) + c_store) + mobius;
            let pred_d = pred_run - pred_nf;
            let pred_nmin = (pred_d > 0.0).then(|| (pred_f / pred_d).floor() as u64 + 1);
            let pick_nf = pred_d > 0.0;

            // Discover → persist → reconstruct.
            let t = template(&c);
            let var: Vec<usize> = (D..D + c.v).collect();
            let s = Instant::now();
            let mut receipts = vec![];
            for set in NormalForm::probe_sets(c.v, affine) {
                receipts.push(store.execute(&bits_p, &NormalForm::probe_point(&t, &var, set))?);
            }
            let mut probes = vec![];
            for rc in &receipts {
                probes.push(bits(store.load(rc)?.ok_or("stored probe missing")?));
            }
            let nf = NormalForm::from_probes(&probes, c.v, affine, popcount)?;
            let meas_f = s.elapsed().as_secs_f64();

            // Exactness on 100 random queries against the reference interpreter.
            let mut r = Rng(c.seed ^ 0x77);
            let mut exact = true;
            let mut full = t.clone();
            let mut last_q = vec![];
            for _ in 0..100 {
                let q: Vec<BitVector> = (0..c.v).map(|_| r.bits()).collect();
                full[D..].clone_from_slice(&q);
                exact &= nf.eval(&q)? == p.run(&full)?;
                last_q = q;
            }
            p15 += exact as usize;

            let meas_run = median(31, || drop(black_box(p.run_fused(&full).unwrap())));
            let meas_nf = median(31, || drop(black_box(nf.eval(&last_q).unwrap())));
            let meas_int = median(7, || drop(black_box(p.run(&full).unwrap())));
            let meas_d = meas_run - meas_nf;
            let meas_nmin = (meas_d > 0.0).then(|| (meas_f / meas_d).floor() as u64 + 1);

            for (pr, me) in [(pred_run, meas_run), (pred_nf, meas_nf)] {
                p16_total += 1;
                p16_hits += ((pr - me).abs() <= 0.25 * me) as usize;
            }
            let faster_nf = meas_nf < meas_run;
            let tie = (meas_nf - meas_run).abs() <= 0.10 * meas_run.max(meas_nf);
            p17 += (tie || pick_nf == faster_nf) as usize;
            if ops >= 8 * nf.program().len() {
                p18_fast_n += 1;
                p18_fast += (meas_run >= 4.0 * meas_nf) as usize;
            }
            if let (Some(a), Some(b)) = (pred_nmin, meas_nmin) {
                p18_nmin_n += 1;
                let (a, b) = (a as f64, b as f64);
                p18_nmin += ((a - b).abs() <= 1.0 || (a - b).abs() <= 0.25 * b) as usize;
            }
            if c.n >= 256 {
                p20.1 += 1;
                p20.0 += (meas_int >= 2.0 * meas_run) as usize;
            }
            let us = |x: f64| x * 1e6;
            let nm = |x: Option<u64>| x.map_or("-".into(), |n| n.to_string());
            println!(
                "v={} n={:4} {} {:?} {:5} {:3}/{:3} | {:8.1} {:7.1} {:8.1} {:>5} {} | {:8.1} {:7.1} {:9.1} {:8.1} {:>5} | {exact} {} {}",
                c.v,
                c.n,
                if c.flavour_affine { "aff" } else { "gen" },
                class,
                ops,
                nf.program().len(),
                nf_ops(c.v, affine),
                us(pred_run),
                us(pred_nf),
                us(pred_f),
                nm(pred_nmin),
                if pick_nf { "NF " } else { "RUN" },
                us(meas_run),
                us(meas_nf),
                us(meas_int),
                us(meas_f),
                nm(meas_nmin),
                nf.masks().len(),
                mask_digest(&nf)
            );
        }
        println!("affine flavour classified affine: {cls_ok}/12");
        println!("P15 exact cases: {p15}/24");
        println!("P16 predictions within 25%: {p16_hits}/{p16_total}");
        println!("P17 selection correct (10% ties): {p17}/24");
        println!("P18a NF >= 4x where ops >= 8 nf_ops: {p18_fast}/{p18_fast_n}");
        println!("P18b n_min within +-1 or 25%: {p18_nmin}/{p18_nmin_n}");
        println!("P20 interpreter >= 2x fused for n >= 256: {}/{}", p20.0, p20.1);
        println!("bytes per query: run reads (4+v)*8 KiB inputs, NF reads (v + masks)*8 KiB");
        Ok(())
    }
}
