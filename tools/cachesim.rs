//! cachesim: replay a moetrace TSV (corpus phase pos layer e0..e7) against expert caches of C units (unit = (layer, expert)).
//! Policies: LRU, LFU (history count, ties by recency), Belady (evict the unit used farthest in the future; offline optimum).
//! The cache is reset per corpus and warmed by the prompt phase (P); misses are counted on decode tokens (G) only.
//! Also reports the mean per-layer overlap |S_t ∩ S_{t-1}| / 8 between consecutive decode tokens.
//! Run: cachesim trace.tsv C1 [C2 ...]
use std::collections::{BTreeSet, HashMap};

fn sim(acc: &[(u32, bool)], cap: usize, pol: u8) -> u64 {
    let n = acc.len();
    let mut next = vec![usize::MAX; n];
    let mut last: HashMap<u32, usize> = HashMap::new();
    for i in (0..n).rev() { if let Some(&j) = last.get(&acc[i].0) { next[i] = j; } last.insert(acc[i].0, i); }
    let mut key: HashMap<u32, (usize, usize)> = HashMap::new(); // unit -> (k1, k2) key in set
    let mut cnt: HashMap<u32, usize> = HashMap::new();
    let mut set: BTreeSet<(usize, usize, u32)> = BTreeSet::new();
    let mut miss = 0u64;
    for (i, &(u, g)) in acc.iter().enumerate() {
        let c = { let e = cnt.entry(u).or_insert(0); *e += 1; *e };
        let k = match pol { 0 => (i, 0), 1 => (c, i), _ => (usize::MAX - next[i], 0) }; // smallest key is evicted
        if let Some(old) = key.remove(&u) { set.remove(&(old.0, old.1, u)); }
        else {
            if g { miss += 1; }
            if set.len() >= cap { let v = *set.iter().next().unwrap(); set.remove(&v); key.remove(&v.2); }
        }
        set.insert((k.0, k.1, u)); key.insert(u, k);
    }
    miss
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let txt = std::fs::read_to_string(&a[1]).unwrap();
    // corpus -> ordered (phase, pos, layer, experts)
    let mut by: Vec<Vec<(bool, usize, u32, Vec<u32>)>> = Vec::new();
    for l in txt.lines() {
        let f: Vec<&str> = l.split('\t').collect();
        let c: usize = f[0].parse().unwrap();
        while by.len() <= c { by.push(Vec::new()); }
        let e: Vec<u32> = f[4..12].iter().map(|x| x.parse().unwrap()).collect();
        by[c].push((f[1] == "G", f[2].parse().unwrap(), f[3].parse().unwrap(), e));
    }
    let caps: Vec<usize> = a[2..].iter().map(|x| x.parse().unwrap()).collect();
    println!("corpus\tG_tokens\toverlap\tC\tLRU\tLFU\tBelady\t(misses per decode token)");
    let mut tot = vec![[0u64; 3]; caps.len()]; let mut tg = 0u64; let (mut ov_s, mut ov_n) = (0f64, 0u64);
    for (ci, rows) in by.iter_mut().enumerate() {
        rows.sort_by_key(|r| (r.1, r.2)); // position, then layer = execution order
        let acc: Vec<(u32, bool)> = rows.iter().flat_map(|r| r.3.iter().map(move |&e| (r.2 * 256 + e, r.0))).collect();
        let g: Vec<&(bool, usize, u32, Vec<u32>)> = rows.iter().filter(|r| r.0).collect();
        let ntok = g.iter().map(|r| r.1).collect::<BTreeSet<_>>().len() as u64;
        let mut prev: HashMap<u32, &Vec<u32>> = HashMap::new(); let (mut s, mut k) = (0f64, 0u64);
        for r in &g { if let Some(p) = prev.get(&r.2) { s += r.3.iter().filter(|e| p.contains(e)).count() as f64 / 8.0; k += 1; } prev.insert(r.2, &r.3); }
        ov_s += s; ov_n += k; tg += ntok;
        for (j, &c) in caps.iter().enumerate() {
            let m: Vec<u64> = (0..3).map(|p| sim(&acc, c, p)).collect();
            for p in 0..3 { tot[j][p] += m[p]; }
            println!("{ci}\t{ntok}\t{:.3}\t{c}\t{:.1}\t{:.1}\t{:.1}", s / k.max(1) as f64, m[0] as f64 / ntok as f64, m[1] as f64 / ntok as f64, m[2] as f64 / ntok as f64);
        }
    }
    for (j, &c) in caps.iter().enumerate() {
        println!("ALL\t{tg}\t{:.3}\t{c}\t{:.1}\t{:.1}\t{:.1}", ov_s / ov_n as f64, tot[j][0] as f64 / tg as f64, tot[j][1] as f64 / tg as f64, tot[j][2] as f64 / tg as f64);
    }
}

#[cfg(test)]
mod t {
    #[test]
    fn belady_never_worse_and_textbook() {
        // sequence 1 2 3 1 2 4 1 2, cap 2, all counted
        let acc: Vec<(u32, bool)> = [1, 2, 3, 1, 2, 4, 1, 2].iter().map(|&u| (u, true)).collect();
        let (lru, bel) = (super::sim(&acc, 2, 0), super::sim(&acc, 2, 2));
        assert_eq!(lru, 8); // LRU thrashes
        assert_eq!(bel, 6); // OPT by hand: misses at 1,2,3,2,4,2
        assert!(bel <= super::sim(&acc, 2, 1));
    }
}
