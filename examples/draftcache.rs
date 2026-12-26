//! draftcache OUT < token-lines: build a llama.cpp n-gram lookup cache (common_ngram_cache_save format)
//! from earlier model outputs, one output per line as whitespace-separated token ids. Served with
//! `llama-server --spec-type ngram-cache -lcd OUT`, it drafts tokens that earlier formalizations
//! produced after the same 1..4 tokens; under CROC_FA_TILE_MIN=1 verification is exact (Q9-41).
use std::collections::HashMap;
use std::io::{BufRead, Write};

const NMAX: usize = 4; // LLAMA_NGRAM_MIN..LLAMA_NGRAM_MAX = 1..4

fn build(lines: &[Vec<i32>]) -> HashMap<[i32; NMAX], HashMap<i32, i32>> {
    let mut c: HashMap<[i32; NMAX], HashMap<i32, i32>> = HashMap::new();
    for t in lines {
        for n in 1..=NMAX {
            for i in n..t.len() {
                let mut key = [-1i32; NMAX]; // LLAMA_TOKEN_NULL padding
                key[..n].copy_from_slice(&t[i - n..i]);
                *c.entry(key).or_default().entry(t[i]).or_default() += 1;
            }
        }
    }
    c
}

fn main() {
    let out = std::env::args().nth(1).expect("usage: draftcache OUT < token-lines");
    let lines: Vec<Vec<i32>> = std::io::stdin().lock().lines()
        .map(|l| l.unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect())
        .collect();
    let c = build(&lines);
    let mut w = std::io::BufWriter::new(std::fs::File::create(&out).unwrap());
    for (k, part) in &c {
        for x in k { w.write_all(&x.to_le_bytes()).unwrap(); }
        w.write_all(&(part.len() as i32).to_le_bytes()).unwrap();
        for (tok, cnt) in part {
            w.write_all(&tok.to_le_bytes()).unwrap();
            w.write_all(&cnt.to_le_bytes()).unwrap();
        }
    }
    eprintln!("{} outputs, {} n-gram keys -> {out}", lines.len(), c.len());
}

#[test]
fn counts_follow_each_context() {
    let c = build(&[vec![1, 2, 3, 1, 2, 4]]);
    assert_eq!(c[&[1, 2, -1, -1]], HashMap::from([(3, 1), (4, 1)]));
    assert_eq!(c[&[2, 3, 1, 2]][&4], 1);
}
