//! cachesim: replay a moetrace TSV (corpus phase pos layer e0..e7) against expert caches of C units (unit = (layer, expert)).
//! Policies: LRU, LFU (history count, ties by recency), Belady (evict the unit used farthest in the future; offline optimum).
//! The cache is reset per corpus and warmed by the prompt phase (P); misses are counted on decode tokens (G) only.
//! Also reports the mean per-layer overlap |S_t ∩ S_{t-1}| / 8 between consecutive decode tokens.
//! Run: cachesim trace.tsv C1 [C2 ...]
//! Cost mode (Q9-20): cachesim cost model.gguf trace.tsv pred.tsv Cb_MB Tc_ms Bd_GBs Bp_GBs [k] [Bk_GBs]
//!   +KICK variants: demand misses of a layer are requested as large reads (bandwidth Bk) on the shared channel once the true top-8 is known.
//!   byte-weighted units (per-layer expert size from the GGUF), capacity in MB, time per decode token =
//!   Tc + demand stall (bytes / Bd, in the compute thread) + wait for late prefetches (one channel at Bp, overlapped with compute).
//!   Policies: LRU, SLRU (probation/protected, like the kernel's inactive/active lists), LFU, BELADY (offline reference, demand only),
//!   PF (crocpf as deployed: observe l_out when (l+1)%2==0, fadvise top-k of the next 2 layers, LRU), PRP (PF prefetch + eviction of the
//!   resident unit with the lowest causal expected reuse per byte; FREQ prior from the other corpora + online counts + PREV; predicted set protected).
#[path = "../runtime/src/gguf.rs"] mod gguf;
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

type Tok = (bool, usize, Vec<[u32; 8]>); // (decode?, pos, experts per layer)
type Pred = HashMap<(usize, usize, u32), Vec<(u32, Vec<u32>)>>; // (corpus, pos, l_obs) -> [(target layer, ranked experts)]

fn load_trace(path: &str) -> Vec<Vec<Tok>> {
    let mut by: Vec<HashMap<usize, Tok>> = Vec::new();
    for l in std::fs::read_to_string(path).unwrap().lines() {
        let f: Vec<&str> = l.split('\t').collect();
        let (c, pos, layer): (usize, usize, usize) = (f[0].parse().unwrap(), f[2].parse().unwrap(), f[3].parse().unwrap());
        while by.len() <= c { by.push(HashMap::new()); }
        let t = by[c].entry(pos).or_insert_with(|| (f[1] == "G", pos, vec![[u32::MAX; 8]; 40]));
        for j in 0..8 { t.2[layer][j] = f[4 + j].parse().unwrap(); }
    }
    by.into_iter().map(|m| { let mut v: Vec<Tok> = m.into_values().collect(); v.sort_by_key(|t| t.1); v }).collect()
}

fn load_pred(path: &str) -> Pred {
    let mut p: Pred = HashMap::new();
    for l in std::fs::read_to_string(path).unwrap().lines() {
        let f: Vec<u32> = l.split('\t').map(|x| x.parse().unwrap()).collect();
        p.entry((f[0] as usize, f[1] as usize, f[2])).or_default().push((f[3], f[4..].to_vec()));
    }
    p
}

/// bytes of one (layer, expert) unit: gate + up + down expert slices
fn unit_sizes(model: &str) -> Vec<f64> {
    let (_, infos, _) = gguf::infos(model);
    (0..40).map(|l| ["gate", "up", "down"].iter().map(|k| {
        let i = infos.iter().find(|i| i.0 == format!("blk.{l}.ffn_{k}_exps.weight")).unwrap();
        let bs = match i.2 { 18 => 98.0, 22 => 82.0, 23 => 136.0, 14 => 210.0, t => panic!("type {t}") };
        (i.1[0] * i.1[1]) as f64 / 256.0 * bs
    }).sum()).collect()
}

#[derive(Clone, Copy, PartialEq)]
enum Pol { Lru, Slru, Lfu, Belady, Pf, Prp, Pfk, Prpk }
#[derive(Clone, Copy)]
struct Meta { last: u64, cnt: u32, prot: bool, arrive: f64, next: usize, pf: bool }
#[derive(Default, Debug, Clone, Copy)]
struct Out { tok: u64, demand: f64, pf: f64, pf_waste: f64, stall: f64, wait: f64 }

/// Resident set with an ordered eviction index for the static-key policies (PRP scans, its value changes every token).
struct Cache<'a> { pol: Pol, size: &'a [f64], res: HashMap<u32, Meta>, ord: BTreeSet<(i64, i64, u32)>, used: f64, prot_bytes: f64, prot_ord: BTreeSet<(u64, u32)> }
impl<'a> Cache<'a> {
    fn k(&self, m: &Meta) -> (i64, i64) {
        match self.pol {
            Pol::Lru | Pol::Pf | Pol::Prp | Pol::Pfk | Pol::Prpk => (0, m.last as i64),
            Pol::Slru => (m.prot as i64, m.last as i64),
            Pol::Lfu => (m.cnt as i64, m.last as i64),
            Pol::Belady => (-(m.next.min(i64::MAX as usize) as i64), 0),
        }
    }
    fn sz(&self, u: u32) -> f64 { self.size[(u / 256) as usize] }
    fn put(&mut self, u: u32, m: Meta) {
        if let Some(old) = self.res.get(&u).copied() { let k = self.k(&old); self.ord.remove(&(k.0, k.1, u)); if old.prot { self.prot_ord.remove(&(old.last, u)); } } else { self.used += self.sz(u); }
        let k = self.k(&m); self.ord.insert((k.0, k.1, u));
        if m.prot { self.prot_ord.insert((m.last, u)); }
        self.res.insert(u, m);
    }
    fn del(&mut self, u: u32) -> Meta {
        let m = self.res.remove(&u).unwrap(); let k = self.k(&m); self.ord.remove(&(k.0, k.1, u));
        if m.prot { self.prot_ord.remove(&(m.last, u)); self.prot_bytes -= self.sz(u); }
        self.used -= self.sz(u); m
    }
    /// evict until `used <= limit`; units in `protect` are skipped while others exist
    fn evict(&mut self, limit: f64, protect: &BTreeSet<u32>, val: &dyn Fn(u32) -> f64, o: &mut Out, g: bool) {
        if self.pol == Pol::Slru {
            while self.prot_bytes > limit.max(0.0) * 0.5 {
                let Some(&(_, u)) = self.prot_ord.iter().next() else { break };
                let mut m = self.res[&u]; m.prot = false; self.prot_bytes -= self.sz(u); self.put(u, m);
            }
        }
        while self.used > limit && !self.res.is_empty() {
            let victim = if self.pol == Pol::Prp || self.pol == Pol::Prpk {
                let pick = |skip: bool| self.res.keys().filter(|u| !skip || !protect.contains(u)).map(|&u| (val(u), u)).min_by(|a, b| a.partial_cmp(b).unwrap()).map(|x| x.1);
                pick(true).or_else(|| pick(false)).unwrap()
            } else {
                self.ord.iter().find(|x| !protect.contains(&x.2)).or_else(|| self.ord.iter().next()).unwrap().2
            };
            let m = self.del(victim);
            if m.pf && g { o.pf_waste += self.sz(victim); }
        }
    }
}

/// Replays one corpus. `prior[u]` = train-corpus use probability per token of unit u (PRP only).
fn cost(toks: &[Tok], pred: &Pred, ci: usize, size: &[f64], cap: f64, tc: f64, bd: f64, bp: f64, bk: f64, k: usize, pol: Pol, prior: &[f64]) -> Out {
    let kick = pol == Pol::Pfk || pol == Pol::Prpk;
    let seq: Vec<u32> = toks.iter().flat_map(|t| (0..40).flat_map(move |l| t.2[l].iter().map(move |&e| l as u32 * 256 + e))).collect();
    let mut nxt = vec![usize::MAX; seq.len()];
    { let mut last: HashMap<u32, usize> = HashMap::new(); for i in (0..seq.len()).rev() { if let Some(&j) = last.get(&seq[i]) { nxt[i] = j; } last.insert(seq[i], i); } }
    let mut c = Cache { pol, size, res: HashMap::new(), ord: BTreeSet::new(), used: 0.0, prot_bytes: 0.0, prot_ord: BTreeSet::new() };
    let (mut clock, mut chan, mut tick, mut ai) = (0f64, 0f64, 0u64, 0usize);
    let mut online = vec![0f64; 40 * 256]; let mut ntok = 0f64;
    let mut prev: Vec<[u32; 8]> = vec![[u32::MAX; 8]; 40];
    let mut protect: BTreeSet<u32> = BTreeSet::new();
    let mut o = Out::default();
    let w = tc / 40.0;
    for t in toks {
        let g = t.0;
        if g { o.tok += 1; }
        // causal expected reuse per byte, fixed for this token (online counts and PREV of the tokens before)
        let val = |u: u32| -> f64 {
            let (l, e) = ((u / 256) as usize, u % 256);
            let p = (online[u as usize] + 20.0 * prior[u as usize]) / (ntok + 20.0);
            (if prev[l].contains(&e) { p.max(0.35) } else { p }) / size[l]
        };
        for l in 0..40usize {
            for &e in &t.2[l] {
                let u = l as u32 * 256 + e; tick += 1;
                if let Some(&m0) = c.res.get(&u) {
                    let mut m = m0;
                    if m.arrive > clock { if g { o.wait += m.arrive - clock; } clock = m.arrive; }
                    if pol == Pol::Slru && !m.prot { m.prot = true; c.prot_bytes += size[l]; }
                    m.last = tick; m.cnt += 1; m.next = nxt[ai]; m.pf = false;
                    c.put(u, m);
                } else {
                    let sz = size[l];
                    if g {
                        o.demand += sz;
                        // KICK: the true top-8 of this layer is known at ffn_moe_topk; missing slices are requested as large reads on the shared channel
                        let dt = if kick { chan = chan.max(clock) + sz / (bk * 1e6); chan - clock } else { sz / (bd * 1e6) };
                        o.stall += dt; clock += dt;
                    }
                    c.evict(cap - sz, &protect, &val, &mut o, g);
                    c.put(u, Meta { last: tick, cnt: 1, prot: false, arrive: 0.0, next: nxt[ai], pf: false });
                }
                ai += 1;
            }
            clock += w;
            if g && pol != Pol::Lru && pol != Pol::Slru && pol != Pol::Lfu && pol != Pol::Belady && (l + 1) % 2 == 0 {
                protect.clear();
                if let Some(v) = pred.get(&(ci, t.1, l as u32)) {
                    for (tgt, r) in v {
                        for &e in r.iter().take(k) {
                            let u = tgt * 256 + e;
                            if pol == Pol::Prp || pol == Pol::Prpk { protect.insert(u); }
                            if c.res.contains_key(&u) { continue; }
                            let sz = size[*tgt as usize];
                            c.evict(cap - sz, &protect, &val, &mut o, g);
                            chan = chan.max(clock) + sz / (bp * 1e6);
                            o.pf += sz; tick += 1;
                            c.put(u, Meta { last: tick, cnt: 0, prot: false, arrive: chan, next: usize::MAX, pf: true });
                        }
                    }
                }
            }
        }
        for l in 0..40 { for &e in &t.2[l] { online[l * 256 + e as usize] += 1.0; } }
        ntok += 1.0; prev = t.2.clone();
    }
    o
}

fn cost_main(a: &[String]) {
    let size = unit_sizes(&a[0]);
    let toks = load_trace(&a[1]);
    let pred = load_pred(&a[2]);
    // PRIOR_TRACE: take the PRP frequency prior from a different trace (validation on unseen traces); default leave-one-corpus-out
    let ext: Option<Vec<Vec<Tok>>> = std::env::var("PRIOR_TRACE").ok().map(|f| load_trace(&f));
    let (cap, tc, bd, bp): (f64, f64, f64, f64) = (a[3].parse::<f64>().unwrap() * 1e6, a[4].parse().unwrap(), a[5].parse().unwrap(), a[6].parse().unwrap());
    let k: usize = a.get(7).map_or(16, |x| x.parse().unwrap());
    let bk: f64 = a.get(8).map_or(0.75, |x| x.parse().unwrap());
    println!("# unit MB per layer: min {:.3} max {:.3}; cap {:.0} MB; Tc {tc} ms; Bd {bd} GB/s; Bp {bp} GB/s; k {k}",
        size.iter().cloned().fold(f64::MAX, f64::min) / 1e6, size.iter().cloned().fold(0.0, f64::max) / 1e6, cap / 1e6);
    println!("policy\tcorpus\ttok\tdemand_MB/tok\tprefetch_MB/tok\twaste_MB/tok\tstall_ms/tok\twait_ms/tok\ttotal_ms/tok");
    let pols = [("LRU", Pol::Lru), ("SLRU", Pol::Slru), ("LFU", Pol::Lfu), ("BELADY*", Pol::Belady), ("PF", Pol::Pf), ("PRP", Pol::Prp), ("PF+KICK", Pol::Pfk), ("PRP+KICK", Pol::Prpk)];
    for (name, pol) in pols {
        let mut tot = Out::default();
        for ci in 0..toks.len() {
            // leave-one-corpus-out prior: per-token use probability of each unit in the other corpora
            let mut prior = vec![0f64; 40 * 256]; let mut n = 0f64;
            for (cj, ts) in ext.as_ref().unwrap_or(&toks).iter().enumerate() { if ext.is_none() && cj == ci { continue; } for t in ts { n += 1.0; for l in 0..40 { for &e in &t.2[l] { prior[l * 256 + e as usize] += 1.0; } } } }
            for x in prior.iter_mut() { *x /= n.max(1.0); }
            let o = cost(&toks[ci], &pred, ci, &size, cap, tc, bd, bp, bk, k, pol, &prior);
            let nt = o.tok.max(1) as f64;
            println!("{name}\t{ci}\t{}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}", o.tok, o.demand / 1e6 / nt, o.pf / 1e6 / nt, o.pf_waste / 1e6 / nt, o.stall / nt, o.wait / nt, tc + (o.stall + o.wait) / nt);
            tot.tok += o.tok; tot.demand += o.demand; tot.pf += o.pf; tot.pf_waste += o.pf_waste; tot.stall += o.stall; tot.wait += o.wait;
        }
        let nt = tot.tok.max(1) as f64;
        println!("{name}\tALL\t{}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}", tot.tok, tot.demand / 1e6 / nt, tot.pf / 1e6 / nt, tot.pf_waste / 1e6 / nt, tot.stall / nt, tot.wait / nt, tc + (tot.stall + tot.wait) / nt);
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.get(1).map(String::as_str) == Some("cost") { return cost_main(&a[2..]); }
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
