//! croc CAPDIR "task text": answer through pipeline::Solver.
//! A known task structure is answered from the capability store without the model; otherwise the
//! local model (llama-cli) writes two formalizations, which are checked and, once confirmed,
//! stored for later tasks. Environment: CROC_LLAMA (llama-cli binary), CROC_MODEL (gguf file),
//! optional CROC_THREADS (default 4). With CROC_SERVER=host:port a persistent llama-server is
//! used instead: the shared instruction block goes into the system message, so its KV cache is
//! reused across calls (Q10-6), and the model is not reloaded per call.
use crocmonster::pipeline::{Solver, Source};
use std::process::Command;
use std::time::Instant;

fn model(prompt: &str) -> String {
    let bin = std::env::var("CROC_LLAMA").expect("CROC_LLAMA not set");
    let gguf = std::env::var("CROC_MODEL").expect("CROC_MODEL not set");
    let threads = std::env::var("CROC_THREADS").unwrap_or_else(|_| "4".into());
    let out = Command::new(bin)
        .args(["-m", &gguf, "-cnv", "-st", "-t", &threads, "-c", "2048", "-n", "256", "--temp", "0", "-s", "1", "-rea", "off", "-p", prompt])
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .expect("llama-cli failed to start");
    let text = String::from_utf8_lossy(&out.stdout);
    // the answer lies between the echoed prompt ("> ...") and the statistics line ("Prompt:")
    let mut lines = text.lines().skip_while(|l| !l.starts_with("> ")).skip(1);
    let body: Vec<&str> = lines.by_ref().take_while(|l| !l.contains("Prompt:")).collect();
    let mut s = body.join("\n");
    while let Some(i) = s.find('\u{8}') {
        // spinner: "x\b" pairs
        let start = s[..i].char_indices().last().map_or(i, |(j, _)| j);
        s.replace_range(start..i + 1, "");
    }
    s
}

/// One chat call to a llama-server (HTTP/1.1, Connection: close); system = instruction block.
fn server(addr: &str, system: &str, user: &str) -> String {
    use std::io::{Read, Write};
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

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (Some(dir), Some(text)) = (a.get(1), a.get(2)) else {
        eprintln!("usage: croc CAPDIR \"task text\"");
        std::process::exit(2);
    };
    let mut solver = Solver::open(dir).expect("capability store");
    let t = Instant::now();
    let srv = std::env::var("CROC_SERVER").ok();
    let log = std::env::var("CROC_LOG").ok();
    let (v, src) = solver.answer(text, &mut |p| {
        let out = match &srv {
            // the pipeline prompts are "text instruction-block"; the block becomes the system message
            Some(addr) => server(addr, p.strip_prefix(text.as_str()).unwrap_or(p).trim_start(), text),
            None => model(p),
        };
        // CROC_LOG=file: one line per model call, "arm<TAB>output" (newlines as ';'), for offline replays
        if let Some(f) = &log {
            use std::io::Write;
            let arm = if p.contains(crocmonster::pipeline::EX1) { "F1" } else if p.contains(crocmonster::pipeline::EX2) { "F2" } else { "F3" };
            if let Ok(mut h) = std::fs::OpenOptions::new().create(true).append(true).open(f) {
                let _ = writeln!(h, "{arm}\t{}", out.replace(['\n', '\t'], ";"));
            }
        }
        out
    });
    let secs = t.elapsed().as_secs_f64();
    match (v, src) {
        (Some(q), Source::Capability) => println!("{q}\tcapability\t{secs:.3}s"),
        (Some(q), Source::Model { calls }) => println!("{q}\tmodel x{calls}, checked\t{secs:.1}s"),
        (_, src) => println!("ABSTAIN\t{src:?}\t{secs:.1}s"),
    }
}
