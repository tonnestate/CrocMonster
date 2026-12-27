//! Minimal GGUF reader (tensor infos and data base), shared by examples/q95.rs and tools/moetrace.rs.
use std::io::{Read, Seek};

pub struct R<T: Read>(pub T);
impl<T: Read> R<T> {
    pub fn b<const N: usize>(&mut self) -> [u8; N] {
        let mut x = [0u8; N];
        self.0.read_exact(&mut x).expect("truncated gguf");
        x
    }
    pub fn u32(&mut self) -> u32 { u32::from_le_bytes(self.b()) }
    pub fn u64(&mut self) -> u64 { u64::from_le_bytes(self.b()) }
    pub fn s(&mut self) -> String {
        let n = self.u64() as usize;
        let mut v = vec![0u8; n];
        self.0.read_exact(&mut v).expect("truncated string");
        String::from_utf8_lossy(&v).into_owned()
    }
    /// Skip one metadata value of type t; returns it if it is a u32 (for general.alignment).
    pub fn skip(&mut self, t: u32) -> Option<u64> {
        match t {
            0 | 1 | 7 => { self.b::<1>(); None }
            2 | 3 => { self.b::<2>(); None }
            4 | 5 => Some(self.u32() as u64),
            6 => { self.b::<4>(); None }
            8 => { self.s(); None }
            9 => {
                let (et, n) = (self.u32(), self.u64());
                for _ in 0..n { self.skip(et); }
                None
            }
            10 | 11 => Some(self.u64()),
            12 => { self.b::<8>(); None }
            _ => panic!("unknown gguf type {t}"),
        }
    }
}

pub type Info = (String, Vec<u64>, u32, u64);
/// Tensor infos and the absolute data base of a GGUF file.
pub fn infos(path: &str) -> (R<std::io::BufReader<std::fs::File>>, Vec<Info>, u64) {
    let f = std::fs::File::open(path).expect("open");
    let mut r = R(std::io::BufReader::new(f));
    assert_eq!(&r.b::<4>(), b"GGUF");
    let _ver = r.u32();
    let (nt, nkv) = (r.u64(), r.u64());
    let mut align = 32u64;
    for _ in 0..nkv {
        let k = r.s();
        let t = r.u32();
        let v = r.skip(t);
        if k == "general.alignment" { align = v.unwrap_or(32); }
        if k == "croc.expert_rot" && v == Some(1) { EXPERT_ROT.store(true, std::sync::atomic::Ordering::Relaxed); }
    }
    let mut v = Vec::new();
    for _ in 0..nt {
        let name = r.s();
        let nd = r.u32();
        let dims: Vec<u64> = (0..nd).map(|_| r.u64()).collect();
        let ty = r.u32();
        let off = r.u64();
        v.push((name, dims, ty, off));
    }
    let pos = r.0.stream_position().unwrap();
    (r, v, pos.div_ceil(align) * align)
}
/// E1-36: set by infos() when the file carries croc.expert_rot = 1 (experts stored as W R)
pub static EXPERT_ROT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
