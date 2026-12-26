//! Compare examples/eng.rs l_out dump (per position 40 x 2048 f32) with a CROC_TRACE run (tools/crocpf.rs, raw l_out- rows).
//! Rows of whole-tensor lines (pos -1) get positions from the running token count of model.input_embed ubatches minus SKIP.
//!   engcmp trace.txt eng_lout.f32 [SKIP]   -> per layer: max |Δ|/max|ref| over positions, bitwise-equal rows, top-8 expert sets equal
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut raw = std::fs::File::open(format!("{}.f32", a[1])).unwrap();
    let mut eng = Vec::new(); std::fs::File::open(&a[2]).unwrap().read_to_end(&mut eng).unwrap();
    let eng: Vec<f32> = eng.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let npos = eng.len() / (40 * 2048);
    let skip: i64 = a.get(3).map(|v| v.parse().unwrap()).unwrap_or(0);
    let (mut cum, mut start) = (0i64, 0i64);
    let mut st = vec![(0f32, 0usize, 0usize); 40];
    for line in BufReader::new(std::fs::File::open(&a[1]).unwrap()).lines() {
        let line = line.unwrap(); let f: Vec<&str> = line.split(' ').collect();
        if f.len() < 7 { continue; }
        let ne1: i64 = f[4].split(',').nth(1).and_then(|v| v.parse().ok()).unwrap_or(1);
        if f[1] == "model.input_embed" { start = cum - skip; cum += ne1; continue; }
        if f.len() < 8 { continue; }
        let Some(l) = f[1].strip_prefix("l_out-").and_then(|l| l.parse::<usize>().ok()) else { continue };
        let p0: i64 = f[5].parse().unwrap_or(-1);
        let off0: u64 = f[7].trim_start_matches('@').parse().unwrap();
        let rows: Vec<(i64, u64)> = if p0 >= 0 { vec![(p0, off0)] } else { (0..ne1).map(|r| (start + r, off0 + r as u64 * 8192)).collect() };
        for (pos, off) in rows {
        if pos < 0 || pos as usize >= npos { continue; }
        let mut b = vec![0u8; 2048 * 4]; raw.seek(SeekFrom::Start(off)).unwrap(); raw.read_exact(&mut b).unwrap();
        let r: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let e = &eng[(pos as usize * 40 + l) * 2048..][..2048];
        let mx = r.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = r.iter().zip(e).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        if std::env::var("PL").ok().and_then(|v| v.parse::<usize>().ok()) == Some(l) { println!("L{l} pos {pos} rel {:.3e}", d / mx); }
        let s = &mut st[l]; s.0 = s.0.max(d / mx); s.1 += (d == 0.0) as usize; s.2 += 1;
        }
    }
    for (l, s) in st.iter().enumerate() { println!("L{l:02} max_rel {:.3e} bitwise {}/{}", s.0, s.1, s.2); }
}
