//! Answer test set (quality gauge, owner 2026-12-26): qa model.gguf qa.tsv [max_new=24]
//! Greedy, thinking off (chat template as crocsrv), pass = expected substring (alternatives with |) in the answer, case-insensitive.
//! QA_THINK=1: thinking on, answer = text after </think>. QA_TB=b (E1-20, s1 budget forcing arXiv 2501.19393 / Qwen3 thinking-budget
//! note): after b thinking tokens without </think>, append the Qwen3 early-stop sentence + </think>, then answer in at most max_new tokens.
//! QA_DEER=λ (E1-26, DEER arXiv 2504.15895): at each "Wait" during thinking, probe "\n\n**Final Answer**\n\boxed{" + greedy trial answer;
//! confidence = geometric mean of the max softmax prob of the trial tokens; if > λ the thinking ends there (state restored via Snap, then
//! "</think>\n\n"), else the probe is undone and "Wait" is fed. QA_DUMP=path appends the generated token ids per item.
#[path = "../runtime/src/engine.rs"] mod engine;
#[path = "../runtime/src/tok.rs"] mod tok;
fn greedy(lg: &[f32]) -> u32 { (0..lg.len()).fold(0, |b, j| if lg[j] > lg[b] { j } else { b }) as u32 }
fn pmax(lg: &[f32]) -> f64 { let m = lg.iter().cloned().fold(f32::MIN, f32::max); 1.0 / lg.iter().map(|&v| ((v - m) as f64).exp()).sum::<f64>() }
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mx: usize = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(24);
    let t = tok::Tok::load(&a[1]); let e = engine::Engine::load(&a[1]); let eos = t.id("<|im_end|>"); let tend = t.id("</think>");
    let think = std::env::var("QA_THINK").is_ok(); let tb: Option<usize> = std::env::var("QA_TB").ok().and_then(|v| v.parse().ok());
    let deer: Option<f64> = std::env::var("QA_DEER").ok().and_then(|v| v.parse().ok());
    let txt = |ids: &[u32]| String::from_utf8_lossy(&t.decode(ids)).to_string();
    let (mut pass, mut n, mut ttot) = (0, 0, 0usize); let t0 = std::time::Instant::now();
    for line in std::fs::read_to_string(&a[2]).unwrap().lines().filter(|l| l.contains('\t')) {
        let (q, want) = line.split_once('\t').unwrap();
        let mut st = engine::State::new();
        let pre = if think { "<think>\n" } else { "<think>\n\n</think>\n\n" };
        let mut lg = e.eval(&t.encode(&format!("<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{pre}")), &mut st, &mut |_, _, _| {});
        let (mut clp, mut cn) = (0f64, 0usize); // E1-56: no-think answer confidence = geometric mean of max softmax prob over the answer tokens (incl. end token)
        let mut out = Vec::new(); let mut ended = false; let (mut probes, mut exited, mut lastp) = (0usize, false, 0usize);
        let mut snap = deer.map(|_| engine::Snap::of(&st));
        for _ in 0..(if think { tb.unwrap_or(mx) } else { mx }) {
            let nx = greedy(&lg); if !think { clp += pmax(&lg).ln(); cn += 1; } if Some(nx) == eos { ended = true; break; }
            if let (Some(lam), Some(sn)) = (deer, snap.as_mut()) {
                // E1-26b: Qwen3.6 thinks in numbered steps ("\n\n4.  **Verify..."), never "Wait" (0 probes in E1-26) -> transition point
                // = a new step header with number >= 3 after a blank line (DEER's transition-point idea, adapted to this model's format)
                let nt = txt(&[nx]); let tail = txt(&out[out.len().saturating_sub(3)..]);
                // E1-26c: prose thinking ("But let's double-check", "Thus final answer") -> any new paragraph, >= 32 tokens after the last probe
                let step = tail.ends_with("\n\n") && out.len() >= lastp + 32 && (std::env::var("QA_DEERPARA").is_ok() || nt.trim_start().parse::<u32>().map_or(false, |k| k >= 3));
                if think && !out.contains(&tend.unwrap_or(u32::MAX)) && (nt.trim() == "Wait" || step) {
                    probes += 1; lastp = out.len(); sn.save(&st);
                    let mut l2 = e.eval(&t.encode("\n\n**Final Answer**\n\\boxed{"), &mut st, &mut |_, _, _| {});
                    let (mut lp, mut k) = (0f64, 0usize);
                    for _ in 0..12 { let y = greedy(&l2); if txt(&[y]).contains('}') || Some(y) == eos { break; } lp += pmax(&l2).ln(); k += 1; l2 = e.step(y, &mut st, &mut |_, _| {}); }
                    sn.restore(&mut st);
                    if k > 0 && (lp / k as f64).exp() > lam {
                        exited = true; let f = t.encode("\n</think>\n\n"); lg = e.eval(&f, &mut st, &mut |_, _, _| {}); out.extend(&f);
                        for _ in 0..mx { let y = greedy(&lg); if Some(y) == eos { break; } out.push(y); lg = e.step(y, &mut st, &mut |_, _| {}); }
                        ended = true; break;
                    }
                }
            }
            out.push(nx); lg = e.step(nx, &mut st, &mut |_, _| {});
        }
        let forced = think && tb.is_some() && !ended && !out.iter().any(|&x| Some(x) == tend);
        if forced {
            let f = t.encode("\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n");
            lg = e.eval(&f, &mut st, &mut |_, _, _| {}); out.extend(&f);
        }
        if think && tb.is_some() && !ended { for _ in 0..mx { let nx = greedy(&lg); if Some(nx) == eos { break; } out.push(nx); lg = e.step(nx, &mut st, &mut |_, _| {}); } }
        if let Ok(p) = std::env::var("QA_DUMP") { use std::io::Write; let mut f = std::fs::OpenOptions::new().create(true).append(true).open(p).unwrap();
            writeln!(f, "{}", out.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")).unwrap(); } // E1-21: generated token ids per item, one line
        let full = txt(&out); let ans = if think { full.split_once("</think>").map(|x| x.1.to_string()).unwrap_or_default() } else { full };
        let ok = want.split('|').any(|w| ans.to_lowercase().contains(&w.to_lowercase()));
        n += 1; if ok { pass += 1; } ttot += out.len();
        println!("{}{}{} [{} tok, {} probes, conf {:.4}] {q} -> {}", if ok { "PASS" } else { "FAIL" }, if forced { " [forced]" } else { "" }, if exited { " [deer]" } else { "" }, out.len(), probes, (clp / cn.max(1) as f64).exp(), ans.replace('\n', " "));
    }
    println!("qa {pass}/{n} meantok {:.0} meank {:.2} ({:.0}s)", ttot as f64 / n.max(1) as f64, engine::KSUM.load(std::sync::atomic::Ordering::Relaxed) as f64 / engine::KCNT.load(std::sync::atomic::Ordering::Relaxed).max(1) as f64, t0.elapsed().as_secs_f64());
}
