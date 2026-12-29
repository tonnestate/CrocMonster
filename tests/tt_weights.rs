//! TC-007G item 2, one bounded applicability check (no benchmark): do the integer codes of IQ3_S expert weight tiles admit
//! a certified exact tensor train (RustedDuck `TensorTrain::try_compress`) in any of four tensorizations?
//! Run: CROC_TT_MODEL=<gguf> cargo test --release --test tt_weights -- --ignored --nocapture
#[path = "../tools/gguf.rs"]
#[allow(dead_code)]
mod gguf;
#[path = "../tools/iqtables.rs"]
#[allow(dead_code)]
mod iqtables;
use rustedduck::tensor::TensorTrain;
use std::io::{Read, Seek, SeekFrom};

/// Integer code ls*(+-grid) of the 32 weights of sub-block b in one IQ3_S row block (110 bytes), as the kernel sums them.
fn codes(x: &[u8], b: usize) -> [i128; 32] {
    let (qs, qh, sg, sc) = (&x[2..66], &x[66..74], &x[74..106], &x[106..110]);
    let ls = 2 * ((sc[b / 2] >> (4 * (b & 1))) & 15) as i128 + 1;
    std::array::from_fn(|n| { let (k, j) = (n / 4, n % 4);
        let idx = qs[8 * b + k] as usize | ((((qh[b] as u32) << (8 - k)) & 256) as usize);
        let g = iqtables::IQ3S_GRID[idx].to_le_bytes()[j] as i128;
        if (sg[4 * b + k / 2] >> (4 * (k & 1) + j)) & 1 == 1 { -g * ls } else { g * ls } })
}

/// 32x32 tile c[r][col] in four orders: [32,32], [4,8,4,8] (r1,r2,c1,c2), [4,4,8,8] (r1,c1,r2,c2), [8,8,4,4] (r2,c2,r1,c1).
fn orders(t: &[[i128; 32]; 32]) -> Vec<(&'static str, Vec<usize>, Vec<i128>)> {
    let at = |r1: usize, r2: usize, c1: usize, c2: usize| t[r1 * 8 + r2][c1 * 8 + c2];
    let mut o = vec![("32x32", vec![32, 32], t.iter().flatten().copied().collect()), ("r1r2c1c2", vec![4, 8, 4, 8], Vec::new()),
                     ("r1c1r2c2", vec![4, 4, 8, 8], Vec::new()), ("r2c2r1c1", vec![8, 8, 4, 4], Vec::new())];
    for a in 0..4 { for b in 0..8 { for c in 0..4 { for d in 0..8 { o[1].2.push(at(a, b, c, d)); } } } }
    for a in 0..4 { for c in 0..4 { for b in 0..8 { for d in 0..8 { o[2].2.push(at(a, b, c, d)); } } } }
    for b in 0..8 { for d in 0..8 { for a in 0..4 { for c in 0..4 { o[3].2.push(at(a, b, c, d)); } } } }
    o
}

#[test]
fn positive_control_low_rank_tile_compresses() {
    let t: [[i128; 32]; 32] = std::array::from_fn(|r| std::array::from_fn(|c| (r as i128 % 5 - 2) * (c as i128 % 7 - 3) + (r as i128 % 3) * (c as i128 % 2)));
    for (name, shape, v) in orders(&t) { let tt = TensorTrain::try_compress(&shape, &v);
        if name == "32x32" { let tt = tt.expect("rank-2 matrix must compress"); assert_eq!(tt.ranks(), vec![1, 2, 1]); } }
}

#[test]
#[ignore]
fn iq3s_expert_tiles() {
    let Ok(path) = std::env::var("CROC_TT_MODEL") else { return };
    let (_, infos, base) = gguf::infos(&path);
    let mut f = std::fs::File::open(&path).unwrap();
    for name in ["blk.20.ffn_gate_exps.weight", "blk.20.ffn_up_exps.weight"] {
        let Some((_, dims, ty, off)) = infos.iter().find(|i| i.0 == name) else { eprintln!("{name}: missing"); continue };
        if *ty != 21 { eprintln!("{name}: type {ty}, not IQ3_S, skipped"); continue; }
        let rb = dims[0] as usize / 256 * 110;
        let (mut hit, mut n, mut best) = (vec![0usize; 4], 0usize, vec![usize::MAX; 4]);
        for k in 0..32usize { // 32 tiles spread over experts, row ranges and sub-blocks
            let (e, r0, sb, b) = (k * 7 % dims[2] as usize, (k * 97 % (dims[1] as usize / 32)) * 32, k % (dims[0] as usize / 256), k % 8);
            let mut t = [[0i128; 32]; 32];
            for r in 0..32 { let mut x = vec![0u8; 110];
                f.seek(SeekFrom::Start(base + off + ((e * dims[1] as usize + r0 + r) * rb + sb * 110) as u64)).unwrap(); f.read_exact(&mut x).unwrap();
                t[r] = codes(&x, b); }
            n += 1;
            for (i, (_, shape, v)) in orders(&t).into_iter().enumerate() { if let Some(tt) = TensorTrain::try_compress(&shape, &v) { hit[i] += 1; best[i] = best[i].min(tt.coefficient_count()); } }
        }
        eprintln!("{name} dims {dims:?}: {n} tiles; compressed per order [32x32, r1r2c1c2, r1c1r2c2, r2c2r1c1] = {hit:?}, fewest cells {best:?} of 1024");
    }
}
