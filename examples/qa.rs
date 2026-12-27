//! Answer test set (quality gauge, owner 2026-12-26): qa model.gguf qa.tsv [max_new=24]
//! Greedy, thinking off (chat template as crocsrv), pass = expected substring (alternatives with |) in the answer, case-insensitive.
//! QA_THINK=1: thinking on, answer = text after </think>. QA_TB=b (E1-20, s1 budget forcing arXiv 2501.19393 / Qwen3 thinking-budget
//! note): after b thinking tokens without </think>, append the Qwen3 early-stop sentence + </think>, then answer in at most max_new tokens.
#[path = "../tools/engine.rs"] mod engine;
#[path = "../tools/tok.rs"] mod tok;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mx: usize = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(24);
    let t = tok::Tok::load(&a[1]); let e = engine::Engine::load(&a[1]); let eos = t.id("<|im_end|>"); let tend = t.id("</think>");
    let think = std::env::var("QA_THINK").is_ok(); let tb: Option<usize> = std::env::var("QA_TB").ok().and_then(|v| v.parse().ok());
    let (mut pass, mut n) = (0, 0); let t0 = std::time::Instant::now();
    for line in std::fs::read_to_string(&a[2]).unwrap().lines().filter(|l| l.contains('\t')) {
        let (q, want) = line.split_once('\t').unwrap();
        let mut st = engine::State::new();
        let pre = if think { "<think>\n" } else { "<think>\n\n</think>\n\n" };
        let mut lg = e.eval(&t.encode(&format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{pre}")), &mut st, &mut |_, _, _| {});
        let mut out = Vec::new(); let mut ended = false;
        let greedy = |lg: &[f32]| (0..lg.len()).fold(0, |b, j| if lg[j] > lg[b] { j } else { b }) as u32;
        for _ in 0..(if think { tb.unwrap_or(mx) } else { mx }) { let nx = greedy(&lg); if Some(nx) == eos { ended = true; break; } out.push(nx); lg = e.step(nx, &mut st, &mut |_, _| {}); }
        let forced = think && tb.is_some() && !ended && !out.iter().any(|&x| Some(x) == tend);
        if forced {
            let f = t.encode("\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n");
            lg = e.eval(&f, &mut st, &mut |_, _, _| {}); out.extend(&f);
        }
        if think && tb.is_some() && !ended { for _ in 0..mx { let nx = greedy(&lg); if Some(nx) == eos { break; } out.push(nx); lg = e.step(nx, &mut st, &mut |_, _| {}); } }
        if let Ok(p) = std::env::var("QA_DUMP") { use std::io::Write; let mut f = std::fs::OpenOptions::new().create(true).append(true).open(p).unwrap();
            writeln!(f, "{}", out.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")).unwrap(); } // E1-21: generated token ids per item, one line
        let full = String::from_utf8_lossy(&t.decode(&out)).to_string(); let ans = if think { full.split_once("</think>").map(|x| x.1.to_string()).unwrap_or_default() } else { full };
        let ok = want.split('|').any(|w| ans.to_lowercase().contains(&w.to_lowercase()));
        n += 1; if ok { pass += 1; }
        println!("{}{} {q} -> {}", if ok { "PASS" } else { "FAIL" }, if forced { " [forced]" } else { "" }, ans.replace('\n', " "));
    }
    println!("qa {pass}/{n} meank {:.2} ({:.0}s)", engine::KSUM.load(std::sync::atomic::Ordering::Relaxed) as f64 / engine::KCNT.load(std::sync::atomic::Ordering::Relaxed).max(1) as f64, t0.elapsed().as_secs_f64());
}
