//! Q13-23: masked-number backward check (FOBAR, arXiv 2308.07758, adapted to exact formalization).
//!   CROC_SERVER=host:port bw tasks.tsv answers.tsv id... > out.tsv
//! For each task id and each distinct candidate value of its F1/F2 formalizations: every text number the
//! candidate's program uses is masked in turn by x, the model is told the answer is the candidate and writes
//! a program for x (solve() allowed); calc evaluates it exactly. pass iff x equals the masked number.
//! Output rows: id cand mask_index masked_value bw_value pass; then "S id cand passed tried".
use crocmonster::calc::evaluate;
use crocmonster::pipeline::{formalize, SYNTAX};
use std::collections::HashMap;
use std::io::{Read, Write};

const BWEX: &str = "Im Text ist genau eine gegebene Zahl durch x ersetzt, und die Antwort auf die Frage ist bekannt. Bestimme x: schreibe die Rechnung der Aufgabe mit x als Gleichung und setze x = solve(linke Seite == rechte Seite); die letzte Zeile heißt answer = x. Beispiel: \"Ein Heft kostet x Euro, ein Stift 2 Euro. Tom kauft 4 Hefte und 5 Stifte. Wie viel zahlt Tom? Die Antwort ist 22.\" -> stifte = 5*2; x = solve(4*x + stifte == 22); answer = x";

fn server(addr: &str, system: &str, user: &str) -> String {
    let body = serde_json::json!({
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0, "seed": 1, "max_tokens": 256, "cache_prompt": true
    })
    .to_string();
    let Ok(mut s) = std::net::TcpStream::connect(addr) else { return String::new() };
    let req = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
    let mut resp = String::new();
    if s.write_all(req.as_bytes()).is_err() || s.read_to_string(&mut resp).is_err() {
        return String::new();
    }
    let json = resp.split_once("\r\n\r\n").map_or("", |(_, b)| b);
    serde_json::from_str::<serde_json::Value>(json).ok().and_then(|v| v["choices"][0]["message"]["content"].as_str().map(String::from)).unwrap_or_default()
}

/// Byte spans of the digit numbers, same tokenization as formal::numbers.
fn spans(text: &str) -> Vec<(usize, usize)> {
    let b = text.as_bytes();
    let (mut out, mut i) = (Vec::new(), 0);
    while i < b.len() {
        if b[i].is_ascii_digit() && (i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_')) {
            let s = i;
            while i < b.len() && (b[i].is_ascii_digit() || ((b[i] == b',' || b[i] == b'.') && i + 1 < b.len() && b[i + 1].is_ascii_digit())) {
                i += 1;
            }
            out.push((s, i));
        } else {
            i += 1;
        }
    }
    out
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: CROC_SERVER=host:port bw tasks.tsv answers.tsv id...");
        std::process::exit(2);
    }
    let addr = std::env::var("CROC_SERVER").expect("CROC_SERVER not set");
    let log = std::env::var("CROC_LOG").ok();
    let mut ans: HashMap<(String, String), String> = HashMap::new();
    for l in std::fs::read_to_string(&a[2]).unwrap().lines() {
        let c: Vec<&str> = l.split('\t').collect();
        if c.len() >= 4 { ans.insert((c[0].into(), c[1].into()), c[c.len() - 1].replace(";;", "\n")); }
    }
    let system = format!("{SYNTAX} {BWEX}");
    for l in std::fs::read_to_string(&a[1]).unwrap().lines() {
        let f: Vec<&str> = l.split('\t').collect();
        if f.len() < 4 || f[2] != "A1" || !a[3..].iter().any(|i| i == f[0]) { continue; }
        let text = f[3].trim_end_matches(" Antworte nur mit der Zahl.");
        let mut seen = Vec::new();
        for arm in ["F1", "F2"] {
            let Some(out) = ans.get(&(f[0].to_string(), arm.to_string())) else { continue };
            let x = formalize(text, out);
            let (Some(c), Some(unused)) = (x.value, x.unused.clone()) else { continue };
            if seen.contains(&c) { continue; }
            seen.push(c);
            let (mut passed, mut tried) = (0, 0);
            for (k, (s, e)) in spans(text).into_iter().enumerate() {
                let Some(n) = evaluate(&text[s..e]) else { continue };
                if unused.contains(&n) { continue; }
                let user = format!("{}x{} The answer to the question is {c}.", &text[..s], &text[e..]);
                let raw = server(&addr, &system, &user);
                let v = formalize(&user, &raw).value;
                let pass = v == Some(n);
                tried += 1;
                passed += pass as u32;
                println!("{}\t{c}\t{k}\t{n}\t{}\t{pass}", f[0], v.map_or("-".into(), |q| q.to_string()));
                if let Some(p) = &log {
                    if let Ok(mut h) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
                        let _ = writeln!(h, "{}\t{c}\t{k}\t{}", f[0], raw.replace(['\n', '\t'], ";"));
                    }
                }
            }
            println!("S\t{}\t{c}\t{passed}\t{tried}", f[0]);
        }
    }
}

#[test]
fn spans_and_solve() {
    let t = "Ein Heft kostet 3 Euro, ein Stift 2,5 Euro. Tom kauft 4 Hefte.";
    assert_eq!(spans(t).iter().map(|&(s, e)| &t[s..e]).collect::<Vec<_>>(), ["3", "2,5", "4"]);
    let v = formalize("x", "stifte = 5*2;;x = solve(4*x + stifte == 22);;answer = x".replace(";;", "\n").as_str()).value;
    assert_eq!(v, evaluate("3"));
}
