//! E1 sampler: log-softmax, repeat penalty over recent tokens (llama.cpp style: logit/p if >0 else logit*p), top-k, temperature, top-p, xorshift RNG.
#![allow(dead_code)]
pub fn logsm(lg: &[f32]) -> Vec<f32> { let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max); let z = lg.iter().map(|v| ((v - mx) as f64).exp()).sum::<f64>().ln() as f32 + mx; lg.iter().map(|v| v - z).collect() }
/// indices of the k largest values, descending
pub fn topk(v: &[f32], k: usize) -> Vec<usize> {
    let k = k.clamp(1, v.len()); let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.select_nth_unstable_by(k - 1, |&a, &b| v[b].partial_cmp(&v[a]).unwrap()); idx.truncate(k); idx.sort_by(|&a, &b| v[b].partial_cmp(&v[a]).unwrap()); idx
}
pub struct Sampler { pub temp: f32, pub top_k: usize, pub top_p: f32, pub rep: f32, pub rep_n: usize, pub rng: u64 }
impl Sampler {
    pub fn pick(&mut self, logits: &[f32], recent: &[u32]) -> usize {
        let mut lg = logits.to_vec();
        if self.rep != 1.0 { for &t in recent.iter().rev().take(self.rep_n) { let v = &mut lg[t as usize]; *v = if *v > 0.0 { *v / self.rep } else { *v * self.rep }; } }
        if self.temp <= 0.0 { return topk(&lg, 1)[0]; }
        let c = topk(&lg, self.top_k);
        let w: Vec<f64> = c.iter().map(|&i| ((lg[i] - lg[c[0]]) as f64 / self.temp as f64).exp()).collect();
        let z: f64 = w.iter().sum(); let (mut acc, mut n) = (0.0, c.len());
        for (k, v) in w.iter().enumerate() { acc += v / z; if acc >= self.top_p as f64 { n = k + 1; break; } }
        let z2: f64 = w[..n].iter().sum();
        self.rng ^= self.rng << 13; self.rng ^= self.rng >> 7; self.rng ^= self.rng << 17;
        let mut r = (self.rng >> 11) as f64 / (1u64 << 53) as f64 * z2; let mut k = 0;
        while k + 1 < n && r >= w[k] { r -= w[k]; k += 1; }
        c[k]
    }
}
