//! Baseline timings: bit operations, interpreter and persistence.
//! Usage: cargo run --release --example baseline -- <new database file>
//! Prints median [minimum, maximum] over 15 samples, in nanoseconds per call.

use crocmonster::ir::{input_digest, Builder, Limits, Program};
use crocmonster::store::Store;
use crocmonster::BitVector;
use std::hint::black_box;
use std::time::Instant;

const SAMPLES: usize = 15;

fn random(width: usize, state: &mut u64) -> BitVector {
    let words = (0..width / 64)
        .map(|_| {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            *state
        })
        .collect();
    BitVector::from_words(width, words).expect("width is a multiple of 64")
}

/// Repeats short calls so that one sample lasts about two milliseconds.
fn measure(name: &str, width: usize, mut f: impl FnMut()) {
    let start = Instant::now();
    let mut warm = 0u32;
    while start.elapsed().as_micros() < 2000 {
        f();
        warm += 1;
    }
    report(name, width, warm, f);
}

fn report(name: &str, width: usize, calls: u32, mut f: impl FnMut()) {
    let mut ns: Vec<f64> = (0..SAMPLES)
        .map(|_| {
            let start = Instant::now();
            for _ in 0..calls {
                f();
            }
            start.elapsed().as_nanos() as f64 / f64::from(calls)
        })
        .collect();
    ns.sort_by(f64::total_cmp);
    println!("{name:<12} {width:>9} bits  {:>13.1} [{:.1}, {:.1}]", ns[SAMPLES / 2], ns[0], ns[SAMPLES - 1]);
}

fn hamming(width: usize) -> Program {
    let mut p = Builder::new(Limits { max_nodes: 4, max_total_bits: 3 * width });
    let (a, b) = (p.input(width).unwrap(), p.input(width).unwrap());
    let d = p.xor(a, b).unwrap();
    let n = p.popcount(d).unwrap();
    p.finish(n).unwrap()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os().nth(1).ok_or("usage: baseline <new database file>")?;
    let mut store = Store::open(path)?;
    let mut state = 0x9e37_79b9_7f4a_7c15;
    for width in [1 << 8, 1 << 12, 1 << 16, 1 << 20, 1 << 24] {
        let (mut a, b) = (random(width, &mut state), random(width, &mut state));
        measure("count_ones", width, || {
            black_box(black_box(&a).count_ones());
        });
        measure("xor_assign", width, || black_box(&mut a).xor_assign(black_box(&b)).unwrap());
        measure("and_assign", width, || black_box(&mut a).and_assign(black_box(&b)).unwrap());
        let program = hamming(width);
        let inputs = [random(width, &mut state), random(width, &mut state)];
        measure("interpreter", width, || {
            black_box(program.run(black_box(&inputs)).unwrap());
        });
        measure("digest", width, || {
            black_box(input_digest(black_box(&inputs)));
        });
        // Each call must be a new execution, otherwise nothing is written.
        report("execute", width, 1, || {
            let inputs = [random(width, &mut state), inputs[1].clone()];
            store.execute(&program, &inputs).unwrap();
        });
    }
    Ok(())
}
