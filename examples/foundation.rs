//! End-to-end run: build, execute, commit, reopen, verify.
//! Usage: cargo run --release --example foundation -- <database file>

use crocmonster::ir::{Builder, Limits};
use crocmonster::store::Store;
use crocmonster::BitVector;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os().nth(1).ok_or("usage: foundation <database file>")?;
    let mut p = Builder::new(Limits { max_nodes: 16, max_total_bits: 4096 });
    let (a, b) = (p.input(128)?, p.input(128)?);
    let difference = p.xor(a, b)?;
    let distance = p.popcount(difference)?;
    let program = p.finish(distance)?;
    let inputs = [
        BitVector::from_words(128, vec![0b1011, 1 << 63]).map_err(|e| format!("{e:?}"))?,
        BitVector::from_words(128, vec![0b0001, 1]).map_err(|e| format!("{e:?}"))?,
    ];
    let receipt = Store::open(&path)?.execute(&program, &inputs)?;
    let value = Store::open(&path)?.load(&receipt)?.ok_or("result missing after reopening")?;
    println!("Hamming distance after reopening: {value:?}");
    Ok(())
}
