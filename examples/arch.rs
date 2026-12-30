//! Bauplan eines GGUF-Modells: Metadaten (Skalare, Strings, Array-Längen) und Tensorgruppen (Name mit blk.* , Typ, Form, Schichten).
//!   arch model.gguf
#[path = "../runtime/src/gguf.rs"]
mod gguf;
use std::collections::BTreeMap;

fn val(r: &mut gguf::R<std::io::BufReader<std::fs::File>>, t: u32) -> String {
    match t {
        0 => format!("{}", r.b::<1>()[0]),
        1 => format!("{}", r.b::<1>()[0] as i8),
        2 => format!("{}", u16::from_le_bytes(r.b())),
        3 => format!("{}", i16::from_le_bytes(r.b())),
        4 => format!("{}", r.u32()),
        5 => format!("{}", r.u32() as i32),
        6 => format!("{}", f32::from_le_bytes(r.b())),
        7 => format!("{}", r.b::<1>()[0] != 0),
        8 => { let s = r.s(); if s.len() > 120 { format!("<str {} B>", s.len()) } else { s } }
        9 => {
            let (et, n) = (r.u32(), r.u64());
            let v: Vec<String> = (0..n).map(|_| val(r, et)).collect();
            if n <= 48 && et != 8 { format!("[{}]", v.join(",")) } else { format!("<array type {et} len {n}>") }
        }
        10 => format!("{}", r.u64()),
        11 => format!("{}", r.u64() as i64),
        12 => format!("{}", f64::from_le_bytes(r.b())),
        _ => panic!("type {t}"),
    }
}

fn main() {
    let path = std::env::args().nth(1).expect("arch model.gguf");
    let f = std::fs::File::open(&path).unwrap();
    let mut r = gguf::R(std::io::BufReader::new(f));
    assert_eq!(&r.b::<4>(), b"GGUF");
    let _ = r.u32();
    let (_nt, nkv) = (r.u64(), r.u64());
    for _ in 0..nkv {
        let k = r.s();
        let t = r.u32();
        let v = val(&mut r, t);
        println!("KV {k} = {v}");
    }
    let (_, infos, _) = gguf::infos(&path);
    let mut g: BTreeMap<(String, u32, String), Vec<u32>> = BTreeMap::new();
    for (name, dims, ty, _) in &infos {
        let parts: Vec<&str> = name.split('.').collect();
        let (key, layer) = if parts.len() > 2 && parts[0] == "blk" {
            (format!("blk.*.{}", parts[2..].join(".")), parts[1].parse::<u32>().ok())
        } else { (name.clone(), None) };
        let e = g.entry((key, *ty, format!("{dims:?}"))).or_default();
        if let Some(l) = layer { e.push(l); }
    }
    for ((k, ty, d), ls) in &g {
        let span = if ls.is_empty() { String::new() } else if ls.len() <= 12 { format!("{ls:?}") } else { format!("{} layers {}..{}", ls.len(), ls[0], ls[ls.len() - 1]) };
        println!("T {k} type {ty} {d} {span}");
    }
}
