//! coact: how well can layer l+1's top-8 experts be predicted before layer l+1 runs? (Q9-9, H-J3 co-activation part)
//! Input: moetrace TSV. Evaluated on decode tokens (G), leave-one-corpus-out training on all tokens of the other corpora.
//! Predictors (recall@k = |pred_k ∩ S_{t,l+1}| / 8): FREQ (train frequency of (l+1,e')), PREV (S_{t-1,l+1}, k=8 only),
//! COACT (Σ_{e∈S_{t,l}} count[(l,e)->(l+1,e')]), PREV+COACT (PREV set first, then COACT order).
//! Run: coact trace.tsv
use std::collections::HashMap;
type Tok = HashMap<u32, [u32; 8]>; // layer -> experts
fn main() {
    let txt = std::fs::read_to_string(std::env::args().nth(1).unwrap()).unwrap();
    let mut seq: Vec<Vec<(bool, usize, Tok)>> = Vec::new(); // corpus -> tokens
    let mut idx: Vec<HashMap<usize, usize>> = Vec::new();
    for l in txt.lines() {
        let f: Vec<&str> = l.split('\t').collect();
        let c: usize = f[0].parse().unwrap();
        while seq.len() <= c { seq.push(Vec::new()); idx.push(HashMap::new()); }
        let pos: usize = f[2].parse().unwrap();
        let i = *idx[c].entry(pos).or_insert_with(|| { seq[c].push((f[1] == "G", pos, HashMap::new())); seq[c].len() - 1 });
        let e: Vec<u32> = f[4..12].iter().map(|x| x.parse().unwrap()).collect();
        seq[c][i].2.insert(f[3].parse().unwrap(), e.try_into().unwrap());
    }
    for s in seq.iter_mut() { s.sort_by_key(|t| t.1); }
    let nc = seq.len();
    let names = ["FREQ", "PREV", "COACT", "PREV+COACT"];
    let ks = [8usize, 16, 32];
    let mut tot = vec![vec![0f64; ks.len()]; 4]; let mut n = 0f64;
    for test in 0..nc {
        let mut co: HashMap<(u32, u32), HashMap<u32, f64>> = HashMap::new(); // (l,e) -> e' counts in l+1
        let mut fr: HashMap<u32, HashMap<u32, f64>> = HashMap::new();
        for (c, s) in seq.iter().enumerate() { if c == test { continue; }
            for t in s { for (&l, es) in &t.2 { for &e2 in es { *fr.entry(l).or_default().entry(e2).or_default() += 1.0; }
                if let Some(nx) = t.2.get(&(l + 1)) { for &e in es { let m = co.entry((l, e)).or_default(); for &e2 in nx { *m.entry(e2).or_default() += 1.0; } } } } } }
        let s = &seq[test];
        for ti in 1..s.len() { if !s[ti].0 { continue; }
            for l in 0..39u32 {
                let (Some(cur), Some(truth), Some(prev)) = (s[ti].2.get(&l), s[ti].2.get(&(l + 1)), s[ti - 1].2.get(&(l + 1))) else { continue };
                let rank = |m: &HashMap<u32, f64>| { let mut v: Vec<(u32, f64)> = m.iter().map(|(&a, &b)| (a, b)).collect(); v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0))); v.into_iter().map(|x| x.0).collect::<Vec<u32>>() };
                let freq = fr.get(&(l + 1)).map(rank).unwrap_or_default();
                let mut sc: HashMap<u32, f64> = HashMap::new();
                for &e in cur { if let Some(m) = co.get(&(l, e)) { for (&e2, &v) in m { *sc.entry(e2).or_default() += v; } } }
                let coact = rank(&sc);
                let mut pc: Vec<u32> = prev.to_vec(); for &e in &coact { if !pc.contains(&e) { pc.push(e); } }
                let preds = [freq, prev.to_vec(), coact, pc];
                for (p, pr) in preds.iter().enumerate() { for (j, &k) in ks.iter().enumerate() {
                    tot[p][j] += pr.iter().take(k).filter(|e| truth.contains(e)).count() as f64 / 8.0; } }
                n += 1.0;
            }
        }
    }
    println!("predictor\trecall@8\trecall@16\trecall@32\t(n = {n} decode token-layer pairs)");
    for p in 0..4 { println!("{}\t{:.3}\t{:.3}\t{:.3}", names[p], tot[p][0] / n, tot[p][1] / n, tot[p][2] / n); }
}
