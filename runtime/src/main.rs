//! croc-e1 MODEL.gguf [--max N] [--program]: prompt from stdin, greedy continuation to stdout, usage to stderr.
//! `--program` constrains decoding to the program grammar (`e1::PROGRAM_GRAMMAR`).
use crocmonster_runtime::e1::{Llm, PROGRAM_GRAMMAR};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let Some(model) = a.get(1).filter(|m| !m.starts_with("--")) else {
        eprintln!("usage: croc-e1 MODEL.gguf [--max N] [--program] < prompt");
        std::process::exit(2)
    };
    let max = a.iter().position(|x| x == "--max").and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(256);
    let grammar = a.iter().any(|x| x == "--program").then_some(PROGRAM_GRAMMAR);
    let prompt = std::io::read_to_string(std::io::stdin()).unwrap_or_default();
    let mut m = Llm::load("", model, 8192, 4, 256).unwrap_or_else(|e| { eprintln!("croc-e1: {e}"); std::process::exit(3) });
    let toks = m.encode(&prompt);
    match m.generate(&toks, max, grammar, &mut |_| false) {
        Ok((text, u)) => {
            println!("{text}");
            eprintln!("{{\"prompt\":{},\"reused\":{},\"generated\":{},\"prompt_ms\":{:.1},\"gen_ms\":{:.1}}}", u.prompt, u.reused, u.generated, u.prompt_ms, u.gen_ms);
        }
        Err(e) => { eprintln!("croc-e1: {e}"); std::process::exit(1) }
    }
}
