//! E1 terminal chat on the own engine (counterpart of /root/q4/chat.sh / llama-cli -cnv): streams tokens, keeps the recurrent state
//! across turns so each turn only computes its new tokens.   crocchat model.gguf   (SYS=system prompt, TEMP=0.7, THINK=1 enables thinking)
#[path = "../runtime/src/engine.rs"] mod engine;
#[path = "../runtime/src/tok.rs"] mod tok;
#[path = "../runtime/src/sample.rs"] mod sample;
use std::io::{BufRead, Write};
fn main() {
    let path = std::env::args().nth(1).expect("crocchat model.gguf");
    let t = tok::Tok::load(&path); let e = engine::Engine::load(&path); let mut st = engine::State::new();
    let stops: Vec<u32> = [t.eos].into_iter().chain(t.id("<|im_end|>")).collect();
    let sys = std::env::var("SYS").unwrap_or("Du bist ein hilfreicher Assistent. Antworte knapp und auf Deutsch.".into());
    let think = std::env::var("THINK").as_deref() == Ok("1");
    let mut sm = sample::Sampler { temp: std::env::var("TEMP").ok().and_then(|v| v.parse().ok()).unwrap_or(0.7), top_k: 40, top_p: 0.95, rep: 1.05, rep_n: 64,
        rng: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64 | 1 };
    let mut hist: Vec<u32> = Vec::new();
    let mut pending = format!("<|im_start|>system\n{sys}<|im_end|>\n");
    let stdin = std::io::stdin();
    loop {
        print!("\n> "); std::io::stdout().flush().unwrap();
        let mut line = String::new(); if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 { break; }
        let line = line.trim(); if line.is_empty() { continue; } if line == "/exit" { break; }
        pending += &format!("<|im_start|>user\n{line}<|im_end|>\n<|im_start|>assistant\n{}", if think { "<think>\n" } else { "<think>\n\n</think>\n\n" });
        let new = t.encode(&pending); pending.clear();
        let t0 = std::time::Instant::now();
        let mut lg = Vec::new(); for ch in new.chunks(64) { lg = e.eval(ch, &mut st, &mut |_, _, _| {}); } hist.extend(&new);
        let tp = t0.elapsed().as_secs_f32();
        let (mut out, mut shown) = (Vec::new(), 0usize);
        let t1 = std::time::Instant::now();
        loop {
            let id = sm.pick(&lg, &hist) as u32;
            hist.push(id);
            if stops.contains(&id) { lg = e.step(id, &mut st, &mut |_, _| {}); break; } // feed <|im_end|> so the next turn continues the state
            out.push(id);
            let s = t.decode(&out); let valid = match std::str::from_utf8(&s) { Ok(v) => v.len(), Err(er) => er.valid_up_to() };
            if valid > shown { print!("{}", std::str::from_utf8(&s[shown..valid]).unwrap()); std::io::stdout().flush().unwrap(); shown = valid; }
            lg = e.step(id, &mut st, &mut |_, _| {});
        }
        pending.push('\n'); // template: "<|im_end|>\n" between turns
        eprintln!("\n[{} prompt tokens {:.1}s, {} tokens {:.2} tok/s]", new.len(), tp, out.len(), out.len() as f32 / t1.elapsed().as_secs_f32());
    }
}
