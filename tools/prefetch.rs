//! Lossless pre-gate expert prefetch for Qwen3.6-35B-A3B (Q9-9b..Q9-13), shared by moetrace.rs and crocpf.rs.
//! At l_out of layer l (observed only when (l+1) % s == 0) compute the exact router of layers l+1..l+s on l_out (post_attention_norm
//! folded in; ranking is RMS-invariant) and posix_fadvise(WILLNEED) the gate/up/down slices of the top-k experts from a worker thread.
#[path = "gguf.rs"]
mod gguf;
use std::os::unix::io::AsRawFd;
extern "C" { fn posix_fadvise(fd: i32, off: i64, len: i64, advice: i32) -> i32; }

pub struct Pf { k: usize, w: Vec<Vec<f32>>, slices: Vec<Vec<(u64, u64, u64)>>, tx: std::sync::mpsc::Sender<(u64, u64)>, last: Vec<Vec<usize>>, pub tok: usize, pub issued: usize, pub s: usize, pub kicked: usize }
impl Pf {
    pub fn load(path: &str, k: usize, s: usize) -> Pf {
        use std::io::{Read, Seek, SeekFrom};
        let (mut r, infos, base) = gguf::infos(path);
        let mut f32t = |name: &str| -> Vec<f32> {
            let (_, dims, ty, off) = infos.iter().find(|i| i.0 == name).unwrap_or_else(|| panic!("{name}"));
            assert_eq!(*ty, 0);
            let n: u64 = dims.iter().product();
            let mut b = vec![0u8; n as usize * 4];
            r.0.seek(SeekFrom::Start(base + off)).unwrap(); r.0.read_exact(&mut b).unwrap();
            b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        let (nl, d) = (40usize, 2048usize);
        let w: Vec<Vec<f32>> = (0..nl).map(|l| {
            let (mut wl, g) = (f32t(&format!("blk.{l}.ffn_gate_inp.weight")), f32t(&format!("blk.{l}.post_attention_norm.weight")));
            for row in wl.chunks_exact_mut(d) { for i in 0..d { row[i] *= g[i]; } } // fold the RMSNorm weight (ranking is RMS-invariant)
            wl }).collect();
        let slices = (0..nl).map(|l| ["gate", "up", "down"].iter().map(|p| {
            let (_, dims, ty, off) = infos.iter().find(|i| i.0 == format!("blk.{l}.ffn_{p}_exps.weight")).unwrap();
            let bs = match ty { 18 => 98, 22 => 82, 23 => 136, t => panic!("type {t}") };
            let per = dims[0] * dims[1] / 256 * bs;
            (base + off, per, dims[2]) }).collect()).collect();
        let (tx, rx) = std::sync::mpsc::channel::<(u64, u64)>();
        let fd = std::fs::File::open(path).unwrap();
        std::thread::spawn(move || { for (o, n) in rx { unsafe { posix_fadvise(fd.as_raw_fd(), o as i64, n as i64, 3) }; } });
        Pf { k, s, w, slices, tx, last: vec![vec![usize::MAX; 256]; nl], tok: 0, issued: 0, kicked: 0 }
    }
    pub fn on_lout(&mut self, l: usize, x: &[f32]) {
        let k = self.k;
        for ahead in 1..=self.s {
            let l2 = l + ahead;
            if l2 >= 40 { continue; }
            let mut sc: Vec<(f32, usize)> = self.w[l2].chunks_exact(2048).enumerate().map(|(e, row)| {
                let mut a = [0f32; 8];
                for (r8, x8) in row.chunks_exact(8).zip(x.chunks_exact(8)) { for j in 0..8 { a[j] += r8[j] * x8[j]; } }
                (a.iter().sum(), e) }).collect();
            if k == 0 { continue; }
            sc.select_nth_unstable_by(k - 1, |a, b| b.0.partial_cmp(&a.0).unwrap());
            for &(_, e) in &sc[..k] {
                if self.last[l2][e] == self.tok || self.last[l2][e].wrapping_add(1) == self.tok { continue; }
                self.last[l2][e] = self.tok;
                for &(o, per, _) in &self.slices[l2] { self.tx.send((o + e as u64 * per, per)).unwrap(); self.issued += 1; }
            }
        }
    }
    /// KICK (Q9-20): the true top-8 of layer l is known once ffn_moe_topk-l is computed; request the slices of experts that
    /// were not already requested for this token, so missing experts arrive as large asynchronous reads instead of page faults.
    pub fn on_topk(&mut self, l: usize, ids: &[i32]) {
        if l >= 40 { return; }
        for &e in ids {
            let e = e as usize; if e >= 256 || self.last[l][e] == self.tok { continue; }
            self.last[l][e] = self.tok; self.kicked += 1;
            for &(o, per, _) in &self.slices[l] { self.tx.send((o + e as u64 * per, per)).unwrap(); self.issued += 1; }
        }
    }
}
