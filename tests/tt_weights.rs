//! TC-007G item 2, one bounded applicability check (no benchmark): do the integer codes of IQ3_S expert weight tiles admit
//! a certified exact tensor train (RustedDuck `TensorTrain::try_compress`) in any of four tensorizations?
//! Run: CROC_TT_MODEL=<gguf> cargo test --release --test tt_weights -- --ignored --nocapture
#[path = "../runtime/src/gguf.rs"]
#[allow(dead_code)]
mod gguf;
#[path = "../runtime/src/iqtables.rs"]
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

/// Exact rank over Q of every unfolding (prefix axes x suffix axes), by RustedDuck's shared observation kernel;
/// r[0] = r[d] = 1. The minimal tensor-train ranks of an order are exactly these ranks.
fn unfolding_ranks(shape: &[usize], v: &[i128]) -> Vec<usize> {
    let mut r = vec![1usize; shape.len() + 1];
    for k in 1..shape.len() {
        let p: usize = shape[..k].iter().product(); let q = v.len() / p;
        let m: Vec<Vec<i128>> = if p <= q { (0..p).map(|i| v[i * q..(i + 1) * q].to_vec()).collect() }
                                else { (0..q).map(|j| (0..p).map(|i| v[i * q + j]).collect()).collect() };
        r[k] = if m.len() < 2 { m.iter().any(|x| x.iter().any(|&c| c != 0)) as usize }
               else { rustedduck::tensor::exact_row_rank(&m, &mut 50_000_000).unwrap_or_else(|| rank_f3(&m)) };
    }
    r
}

/// Rank mod 3 of the first <= 128 columns (RustedDuck GF(3) vector arithmetic). For an integer matrix this is a proved lower
/// bound of the rank over Q (a nonzero minor mod 3 is a nonzero minor over Z); used where exact i128 elimination overflows.
fn rank_f3(m: &[Vec<i128>]) -> usize {
    use rustedduck::gf3::TritVector;
    let mut basis: Vec<(TritVector, usize)> = Vec::new();
    for row in m {
        let trits: Vec<u8> = row.iter().take(128).map(|&c| c.rem_euclid(3) as u8).collect();
        let mut v = TritVector::from_trits(&trits).unwrap();
        for &(b, p) in &basis { match v.at(p) { Some(0) | None => {}, x => v = if x == b.at(p) { v.sub(b) } else { v.add(b) } } }
        let (o, t) = v.planes();
        if o | t != 0 { basis.push((v, (o | t).trailing_zeros() as usize)); }
    }
    basis.len()
}

#[test]
fn unfolding_ranks_match_compressed_train() {
    let v: Vec<i128> = (0..1024).map(|i| { let (a, b, c, d) = (i / 256, i / 32 % 8, i / 8 % 4, i % 8); ((a == c) & (b == d)) as i128 }).collect();
    let t = TensorTrain::try_compress(&[4, 4, 8, 8], &(0..1024).map(|j| { let (a, c, b, d) = (j / 256, j / 64 % 4, j / 8 % 8, j % 8); v[a * 256 + b * 32 + c * 8 + d] }).collect::<Vec<_>>()).unwrap();
    let r = unfolding_ranks(&[4, 4, 8, 8], &(0..1024).map(|j| { let (a, c, b, d) = (j / 256, j / 64 % 4, j / 8 % 8, j % 8); v[a * 256 + b * 32 + c * 8 + d] }).collect::<Vec<_>>());
    assert_eq!(r, t.ranks());
    assert_eq!(unfolding_ranks(&[4, 8, 4, 8], &v), vec![1, 4, 32, 8, 1]);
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
        let (mut min_train, mut rmin, mut rmax) = (vec![usize::MAX; 4], vec![vec![usize::MAX; 3]; 4], vec![vec![0usize; 3]; 4]);
        for k in 0..32usize { // 32 tiles spread over experts, row ranges and sub-blocks
            let (e, r0, sb, b) = (k * 7 % dims[2] as usize, (k * 97 % (dims[1] as usize / 32)) * 32, k % (dims[0] as usize / 256), k % 8);
            let mut t = [[0i128; 32]; 32];
            for r in 0..32 { let mut x = vec![0u8; 110];
                f.seek(SeekFrom::Start(base + off + ((e * dims[1] as usize + r0 + r) * rb + sb * 110) as u64)).unwrap(); f.read_exact(&mut x).unwrap();
                t[r] = codes(&x, b); }
            n += 1;
            for (i, (_, shape, v)) in orders(&t).into_iter().enumerate() {
                if let Some(tt) = TensorTrain::try_compress(&shape, &v) { hit[i] += 1; best[i] = best[i].min(tt.coefficient_count()); }
                let r = unfolding_ranks(&shape, &v);
                let size: usize = (0..shape.len()).map(|k| r[k] * shape[k] * r[k + 1]).sum();
                min_train[i] = min_train[i].min(size);
                for k in 1..shape.len() { rmin[i][k - 1] = rmin[i][k - 1].min(r[k]); rmax[i][k - 1] = rmax[i][k - 1].max(r[k]); }
            }
        }
        eprintln!("{name} dims {dims:?}: {n} tiles; compressed per order [32x32, r1r2c1c2, r1c1r2c2, r2c2r1c1] = {hit:?}, fewest cells {best:?} of 1024");
        eprintln!("{name}: unfolding ranks per cut (min..max over tiles; exact over Q, else the mod-3 lower bound) {:?}; lower bound of the smallest exact train per order {min_train:?} vs 1024 dense",
            (0..4).map(|i| (0..3).filter(|&k| rmax[i][k] > 0).map(|k| format!("{}..{}", rmin[i][k], rmax[i][k])).collect::<Vec<_>>()).collect::<Vec<_>>());
    }
}
