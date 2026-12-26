//! E1 tokenizer for qwen35 GGUF vocabularies: special-token partition, qwen35 pre-split (port of llama.cpp
//! unicode_regex_split_custom_qwen35, unicode.cpp:610), GPT-2 byte encoding, BPE by merge rank (llm_tokenizer_bpe_session, llama-vocab.cpp:611).
#![allow(dead_code)]
use std::collections::HashMap;
use std::io::Read;
#[path = "uniflags.rs"] mod uniflags;

const NUMBER: u16 = 0x2; const LETTER: u16 = 0x4; const MARK: u16 = 0x10; const WS: u16 = 0x100;

pub struct Tok { pub text: Vec<Vec<u8>>, ids: HashMap<Vec<u8>, u32>, ranks: HashMap<(Vec<u8>, Vec<u8>), u32>, specials: Vec<(Vec<u8>, u32)>, b2u: [char; 256], u2b: HashMap<char, u8>, pub eos: u32 }

fn flags(c: u32) -> u16 {
    let r = &uniflags::RANGES;
    if c >= r[r.len() - 1].0 { return 0x1; }
    let i = r.partition_point(|&(s, _)| s <= c) - 1;
    r[i].1 | if uniflags::WS.contains(&c) { WS } else { 0 }
}

/// qwen35 pre-tokenizer: returns word lengths in code points
fn split(c: &[u32]) -> Vec<usize> {
    let n = c.len(); let mut out = Vec::new(); let mut prev = 0usize;
    let cp = |p: usize| if p < n { c[p] } else { u32::MAX };
    let fl = |p: usize| if p < n { flags(c[p]) } else { 0 };
    let mut add = |end: usize, prev: &mut usize| -> usize { let l = end - *prev; if l > 0 { out.push(l); } *prev = end; l };
    let lower = |x: u32| if (b'A' as u32..=b'Z' as u32).contains(&x) { x + 32 } else { x };
    let mut pos = 0;
    while pos < n {
        let (ch, f) = (cp(pos), fl(pos));
        if ch == '\'' as u32 && pos + 1 < n {
            let nx = lower(cp(pos + 1));
            if [b's', b't', b'm', b'd'].iter().any(|&b| nx == b as u32) { pos += add(pos + 2, &mut prev); continue; }
            if pos + 2 < n {
                let nn = lower(cp(pos + 2));
                if (nx == 'r' as u32 && nn == 'e' as u32) || (nx == 'v' as u32 && nn == 'e' as u32) || (nx == 'l' as u32 && nn == 'l' as u32) { pos += add(pos + 3, &mut prev); continue; }
            }
        }
        if !(ch == '\r' as u32 || ch == '\n' as u32 || f & NUMBER != 0) && (f & (LETTER | MARK) != 0 || fl(pos + 1) & (LETTER | MARK) != 0) {
            pos += 1;
            while fl(pos) & (LETTER | MARK) != 0 { pos += 1; }
            add(pos, &mut prev); continue;
        }
        if f & NUMBER != 0 { pos += 1; add(pos, &mut prev); continue; }
        let mut f2 = if ch == ' ' as u32 { fl(pos + 1) } else { f };
        if f2 & (WS | LETTER | MARK | NUMBER) == 0 && f != 0 {
            pos += (ch == ' ' as u32) as usize;
            while f2 & (WS | LETTER | MARK | NUMBER) == 0 && f2 != 0 { pos += 1; f2 = fl(pos); }
            while cp(pos) == '\r' as u32 || cp(pos) == '\n' as u32 { pos += 1; }
            add(pos, &mut prev); continue;
        }
        let (mut nw, mut last_rn) = (0usize, 0usize);
        while fl(pos + nw) & WS != 0 { let c2 = cp(pos + nw); if c2 == '\r' as u32 || c2 == '\n' as u32 { last_rn = pos + nw + 1; } nw += 1; }
        if last_rn > 0 { pos = last_rn; add(pos, &mut prev); continue; }
        if nw > 1 && cp(pos + nw) != u32::MAX { pos += nw - 1; add(pos, &mut prev); continue; }
        if nw > 0 { pos += nw; add(pos, &mut prev); continue; }
        pos += 1; add(pos, &mut prev);
    }
    out
}

/// GGUF metadata reader for the three tokenizer arrays
fn read_meta(path: &str) -> (Vec<Vec<u8>>, Vec<i32>, Vec<Vec<u8>>, u32) {
    let mut r = std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(path).unwrap());
    let b = |n: usize, r: &mut std::io::BufReader<std::fs::File>| { let mut v = vec![0u8; n]; r.read_exact(&mut v).unwrap(); v };
    let u32_ = |v: Vec<u8>| u32::from_le_bytes(v.try_into().unwrap()); let u64_ = |v: Vec<u8>| u64::from_le_bytes(v.try_into().unwrap());
    assert_eq!(b(4, &mut r), b"GGUF"); b(4, &mut r); b(8, &mut r);
    let nkv = u64_(b(8, &mut r));
    let (mut toks, mut types, mut merges, mut eos) = (Vec::new(), Vec::new(), Vec::new(), 0u32);
    fn sz(t: u32) -> usize { match t { 0 | 1 | 7 => 1, 2 | 3 => 2, 4 | 5 | 6 => 4, 10 | 11 | 12 => 8, _ => 0 } }
    for _ in 0..nkv {
        let kl = u64_(b(8, &mut r)) as usize; let k = String::from_utf8(b(kl, &mut r)).unwrap();
        let t = u32_(b(4, &mut r));
        match t {
            8 => { let l = u64_(b(8, &mut r)) as usize; b(l, &mut r); }
            9 => {
                let (et, n) = (u32_(b(4, &mut r)), u64_(b(8, &mut r)) as usize);
                for _ in 0..n {
                    if et == 8 { let l = u64_(b(8, &mut r)) as usize; let s = b(l, &mut r);
                        if k == "tokenizer.ggml.tokens" { toks.push(s) } else if k == "tokenizer.ggml.merges" { merges.push(s) } }
                    else { let v = b(sz(et), &mut r); if k == "tokenizer.ggml.token_type" { types.push(i32::from_le_bytes(v.try_into().unwrap())); } }
                }
            }
            _ => { let v = b(sz(t), &mut r); if k == "tokenizer.ggml.eos_token_id" { eos = u32_(v); } }
        }
    }
    (toks, types, merges, eos)
}

impl Tok {
    pub fn load(path: &str) -> Tok {
        let (text, types, merges, eos) = read_meta(path);
        let mut b2u = ['\0'; 256]; let mut n = 0u32;
        for bt in 0..256u32 { let keep = (33..=126).contains(&bt) || (161..=172).contains(&bt) || (174..=255).contains(&bt);
            b2u[bt as usize] = char::from_u32(if keep { bt } else { n += 1; 255 + n }).unwrap(); }
        let u2b = (0..256).map(|i| (b2u[i], i as u8)).collect();
        let ids = text.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let ranks = merges.iter().enumerate().map(|(i, m)| { let p = m.iter().position(|&c| c == b' ').unwrap(); ((m[..p].to_vec(), m[p + 1..].to_vec()), i as u32) }).collect();
        // llama.cpp caches CONTROL (3) and USER_DEFINED (4) tokens as specials, longest text first
        let mut specials: Vec<(Vec<u8>, u32)> = types.iter().enumerate().filter(|(_, &t)| t == 3 || t == 4).map(|(i, _)| (text[i].clone(), i as u32)).collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        Tok { text, ids, ranks, specials, b2u, u2b, eos }
    }

    fn bpe(&self, word: &str, out: &mut Vec<u32>) {
        let mut sy: Vec<Vec<u8>> = word.chars().map(|c| c.to_string().into_bytes()).collect();
        loop { // lowest rank first, ties to the left (llm_bigram_bpe comparator)
            let mut best: Option<(u32, usize)> = None;
            for i in 0..sy.len().saturating_sub(1) { if let Some(&rk) = self.ranks.get(&(sy[i].clone(), sy[i + 1].clone())) { if best.map_or(true, |(b, _)| rk < b) { best = Some((rk, i)); } } }
            let Some((_, i)) = best else { break };
            let r = sy.remove(i + 1); sy[i].extend(r);
        }
        for s in sy { match self.ids.get(&s) { Some(&id) => out.push(id), None => for ch in String::from_utf8(s).unwrap().chars() { out.push(self.ids[&ch.to_string().into_bytes()]) } } }
    }

    fn plain(&self, t: &str, out: &mut Vec<u32>) {
        let cps: Vec<u32> = t.chars().map(|c| c as u32).collect();
        let mut s = 0;
        for l in split(&cps) {
            let w: String = cps[s..s + l].iter().map(|&c| char::from_u32(c).unwrap()).collect::<String>().bytes().map(|b| self.b2u[b as usize]).collect();
            self.bpe(&w, out); s += l;
        }
    }

    /// text with special tokens parsed (as llama-server does for prompts)
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let (mut out, mut rest) = (Vec::new(), text);
        while !rest.is_empty() {
            let hit = self.specials.iter().filter_map(|(s, id)| std::str::from_utf8(s).ok().and_then(|s| rest.find(s).map(|p| (p, s.len(), *id))))
                .min_by_key(|&(p, l, _)| (p, usize::MAX - l));
            match hit { Some((p, l, id)) => { self.plain(&rest[..p], &mut out); out.push(id); rest = &rest[p + l..]; } None => { self.plain(rest, &mut out); break; } }
        }
        out
    }

    pub fn id(&self, s: &str) -> Option<u32> { self.ids.get(s.as_bytes()).copied() }

    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        let mut o = Vec::new();
        for &i in ids { let t = &self.text[i as usize];
            if self.specials.iter().any(|(_, s)| *s == i) { o.extend(t); continue; }
            for ch in String::from_utf8_lossy(t).chars() { match self.u2b.get(&ch) { Some(&b) => o.push(b), None => o.extend(ch.to_string().bytes()) } } }
        o
    }
}
