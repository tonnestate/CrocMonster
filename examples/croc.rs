//! croc CAPDIR "task text": answer through pipeline::Solver.
//! A known task structure is answered from the capability store without the model; otherwise the
//! local model (llama-cli) writes two formalizations, which are checked and, once confirmed,
//! stored for later tasks. Environment: CROC_LLAMA (llama-cli binary), CROC_MODEL (gguf file),
//! optional CROC_THREADS (default 4).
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

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (Some(dir), Some(text)) = (a.get(1), a.get(2)) else {
        eprintln!("usage: croc CAPDIR \"task text\"");
        std::process::exit(2);
    };
    let mut solver = Solver::open(dir).expect("capability store");
    let t = Instant::now();
    let (v, src) = solver.answer(text, &mut |p| model(p));
    let secs = t.elapsed().as_secs_f64();
    match (v, src) {
        (Some(q), Source::Capability) => println!("{q}\tcapability\t{secs:.3}s"),
        (Some(q), Source::Model { calls }) => println!("{q}\tmodel x{calls}, checked\t{secs:.1}s"),
        (_, src) => println!("ABSTAIN\t{src:?}\t{secs:.1}s"),
    }
}
