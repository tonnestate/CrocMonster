//! coldread: in-process cold read latency of 1 MiB blocks (O_DIRECT, pread), serial and with T threads in parallel.
//! Run: coldread file offsets.txt(MiB indices) threads
//! Fill mode (Q9-25): coldread fill file off_MiB len_MiB fadv|pread threads — time until a cold region is in the page cache,
//! with T threads on disjoint chunks; fadv = posix_fadvise(WILLNEED) per chunk, then a buffered read that waits for the pages.
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
extern "C" { fn posix_fadvise(fd: i32, off: i64, len: i64, advice: i32) -> i32; }
fn fill(a: &[String]) {
    let (off, len, t): (u64, u64, usize) = (a[3].parse::<u64>().unwrap() << 20, a[4].parse::<u64>().unwrap() << 20, a[6].parse().unwrap());
    let fadv = a[5] == "fadv";
    let s = Instant::now();
    let per = len.div_ceil(t as u64);
    std::thread::scope(|sc| { for i in 0..t as u64 { let path = a[2].clone(); sc.spawn(move || {
        let f = std::fs::File::open(&path).unwrap();
        let (o, n) = (off + i * per, per.min(len - (i * per).min(len)));
        if fadv { unsafe { posix_fadvise(f.as_raw_fd(), o as i64, n as i64, 3) }; }
        let mut v = vec![0u8; 1 << 20]; let mut p = 0;
        while p < n { let k = (n - p).min(1 << 20) as usize; f.read_exact_at(&mut v[..k], o + p).unwrap(); p += k as u64; }
    }); } });
    let el = s.elapsed().as_secs_f64();
    println!("fill {} threads={t} {:.0} MiB in {:.2} s = {:.0} MB/s", a[5], len >> 20, el, len as f64 / el / 1e6);
}
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a[1] == "fill" { return fill(&a); }
    let offs: Vec<u64> = std::fs::read_to_string(&a[2]).unwrap().lines().map(|l| l.trim().parse().unwrap()).collect();
    let t: usize = a[3].parse().unwrap();
    let open = || std::fs::OpenOptions::new().read(true).custom_flags(0o40000 /* O_DIRECT */).open(&a[1]).unwrap();
    let buf = || { let v = vec![0u8; 2 << 20]; let p = v.as_ptr() as usize; (v, (4096 - p % 4096) % 4096) };
    let f = open(); let (mut v, o) = buf();
    let mut lat: Vec<f64> = offs.iter().take(32).map(|&m| { let s = Instant::now(); f.read_exact_at(&mut v[o..o + (1 << 20)], m << 20).unwrap(); s.elapsed().as_secs_f64() * 1e3 }).collect();
    lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("serial ms: min {:.2} median {:.2} p90 {:.2} max {:.2}", lat[0], lat[lat.len() / 2], lat[lat.len() * 9 / 10], lat[lat.len() - 1]);
    let rest: Vec<u64> = offs[32..].to_vec();
    let s = Instant::now();
    std::thread::scope(|sc| { for ch in rest.chunks(rest.len().div_ceil(t)) { let ch = ch.to_vec(); let open = &open; sc.spawn(move || { let f = open(); let (mut v, o) = buf(); for m in ch { f.read_exact_at(&mut v[o..o + (1 << 20)], m << 20).unwrap(); } }); } });
    let el = s.elapsed().as_secs_f64() * 1e3;
    println!("parallel {t} threads: {} MiB in {:.2} ms = {:.2} ms/MiB, {:.0} MB/s", rest.len(), el, el / rest.len() as f64, rest.len() as f64 * 1.048576 / el * 1e3);
}
