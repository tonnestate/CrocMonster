//! H62 probe: lookup-table cost, measured three ways against the model (ledger/q1_prediction.md).
use crocmonster::linear::{mul, Costs, Form, Matrix, Operator, Shape};
use crocmonster::BitVector;
use std::hint::black_box;
use std::time::Instant;

fn next(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *s;
    z = (z ^ z >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ z >> 31
}
fn random(w: usize, s: &mut u64) -> BitVector {
    BitVector::from_words(w, (0..w / 64).map(|_| next(s)).collect()).unwrap()
}
/// Median ns per item over seven samples of at least 20 ms.
fn median(items: usize, mut f: impl FnMut()) -> f64 {
    let mut v: Vec<f64> = (0..7).map(|_| {
        let (t, mut calls) = (Instant::now(), 0);
        while calls == 0 || t.elapsed().as_millis() < 20 { f(); calls += 1; }
        t.elapsed().as_nanos() as f64 / (calls * items) as f64
    }).collect();
    v.sort_by(f64::total_cmp);
    v[3]
}

fn sweep(words: usize, bytes: usize, s: &mut u64) -> f64 {
    let count = bytes / (words * 8 + 32);
    let groups = count / 16;
    let pool: Vec<_> = (0..groups * 16).map(|_| random(words * 64, s)).collect();
    let picks: Vec<usize> = (0..groups * 16).map(|i| i % groups * 16 + (next(s) % 16) as usize).collect();
    median(picks.len(), || {
        let mut y = BitVector::zero(words * 64);
        picks.iter().for_each(|&i| y.xor_assign(&pool[i]).unwrap());
        black_box(y);
    })
}

fn main() {
    let mut s = 0x4863_0000u64;
    if std::env::args().nth(1).as_deref() == Some("mul") {
        // Where the time of mul goes: table building alone (A of one row), all steps with the real A, and all
        // steps with an A of the same rows but 64 columns repeated (small footprint), against Costs::mul.
        let costs = Costs::calibrate();
        for (id, m, n) in [("u", 3584, 3584), ("v", 6144, 2048), ("w", 2048, 5120), ("x", 4608, 4608), ("y", 2560, 2560)] {
            let a = Matrix::new(n, (0..m).map(|_| random(n, &mut s)).collect()).unwrap();
            let x = Matrix::new(1024, (0..n).map(|_| random(1024, &mut s)).collect()).unwrap();
            let one = Matrix::new(n, vec![random(n, &mut s)]).unwrap();
            let narrow = Matrix::new(64, (0..m).map(|_| random(64, &mut s)).collect()).unwrap();
            let x64 = Matrix::new(1024, (0..64).map(|_| random(1024, &mut s)).collect()).unwrap();
            let full = median(1, || { black_box(mul(&a, &x, 8)); });
            let table = median(1, || { black_box(mul(&one, &x, 8)); });
            let small = median(1, || { black_box(mul(&narrow, &x64, 8)); });
            let small_table = median(1, || { black_box(mul(&Matrix::new(64, vec![random(64, &mut 1)]).unwrap(), &x64, 8)); });
            let steps = (m * n.div_ceil(8)) as f64;
            let p_full = costs.mul(m, n, 1024, 8);
            let p_table = costs.mul(1, n, 1024, 8);
            println!("{id}: full {:.2} ms (model {:.2}); table {:.2} ms (model {:.2}); per step real A {:.1} ns (model {:.1}), narrow A {:.1} ns",
                full / 1e6, p_full / 1e6, table / 1e6, p_table / 1e6, (full - table) / steps, (p_full - p_table) / steps,
                (small - small_table) / (m * 8) as f64);
        }
        return;
    }
    if std::env::args().nth(1).as_deref() == Some("sweep") {
        for kib in [64usize, 128, 256, 512, 1024, 1536, 2048, 3072, 4096, 5120, 6144, 8192, 10240, 12288, 14336, 16384, 20480, 24576, 32768, 65536] {
            println!("words 56 KiB {kib}: {:.1} ns/lookup", sweep(56, kib << 10, &mut s));
        }
        for w in [16usize, 32, 48, 56, 64, 96, 128] {
            println!("MiB 6.9 words {w}: {:.1} ns/lookup", sweep(w, 7_235_174, &mut s));
        }
        return;
    }
    let costs = Costs::calibrate();
    s = 0x4862_0000u64;
    for (id, m, n) in [("u", 3584usize, 3584usize), ("v", 6144, 2048), ("w", 2048, 5120), ("x", 4608, 4608), ("z", 3072, 3072)] {
        let a = Matrix::new(n, (0..m).map(|_| random(n, &mut s)).collect()).unwrap();
        let fixed: Vec<_> = (0..64).map(|_| random(n, &mut s)).collect();
        let fresh: Vec<_> = (0..4096).map(|_| random(n, &mut s)).collect();
        for g in [4usize, 8] {
            let op = Operator::table(&a, g);
            let t1 = median(64, || fixed.iter().for_each(|x| { black_box(op.apply(x)); }));
            let t2 = median(4096, || fresh.iter().for_each(|x| { black_box(op.apply(x)); }));
            // Calibration loop as in Costs::calibrate, at exactly this width and table size.
            let groups = n.div_ceil(g);
            let count = groups << g;
            let pool: Vec<_> = (0..count).map(|_| random(m.div_ceil(64) * 64, &mut s)).collect();
            let picks: Vec<usize> = (0..count).map(|i| i % groups * (1 << g) + (next(&mut s) % (1 << g)) as usize).collect();
            let per = median(count, || {
                let mut y = BitVector::zero(m.div_ceil(64) * 64);
                picks.iter().for_each(|&i| y.xor_assign(&pool[i]).unwrap());
                black_box(y);
            });
            let t3 = per * groups as f64;
            let t4 = costs.apply(if g == 4 { Form::Table4 } else { Form::Table8 }, Shape { rows: m, cols: n, rank: 0, rest: 0 });
            println!("{id} Table{g}: protocol {t1:.0} fresh {t2:.0} calib-loop {t3:.0} model {t4:.0} ns/vector");
        }
    }
}
