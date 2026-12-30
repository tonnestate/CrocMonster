//! E1 server: own engine (tools/engine.rs) + tokenizer (tools/tok.rs) behind a small llama-server compatible HTTP API.
//!   crocsrv model.gguf [port=8097]
//! GET /health; POST /tokenize {content}; /detokenize {tokens}; /completion {prompt: str|[ids], n_predict, temperature, top_k, top_p, seed, n_probs, stop,
//! repeat_penalty, stream}; POST /v1/chat/completions {messages, max_tokens, temperature, stream} (Qwen chat format; enable_thinking, thinking_budget = forced </think> after N tokens).
//! stream=true answers with server-sent events (llama-server "data: {content}" / OpenAI chat.completion.chunk, then [DONE]).
//! Prompt cache: the recurrent state of the previous request is reused when the new prompt extends its token history.
// ponytail: one request at a time; add a worker queue when several clients must be served concurrently.
#[path = "../runtime/src/engine.rs"] mod engine;
#[path = "../runtime/src/tok.rs"] mod tok;
#[path = "../runtime/src/sample.rs"] mod sample;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};

struct Srv { e: engine::Engine, t: tok::Tok, st: engine::State, hist: Vec<u32>, stops: Vec<u32>, cap: Option<crocmonster::pipeline::Solver>, snaps: Vec<(Vec<u32>, engine::State)> }

impl Srv {
    fn feed(&mut self, toks: &[u32]) -> Vec<f32> {
        let keep = self.hist.len() < toks.len() && toks[..self.hist.len()] == self.hist[..];
        if !keep { self.st.reset(); self.hist.clear(); }
        let mut lg = Vec::new();
        for ch in toks[self.hist.len()..].chunks(64) { lg = self.e.eval(ch, &mut self.st, &mut |_, _, _| {}); }
        self.hist = toks.to_vec();
        lg
    }
    /// generation loop; on_piece gets each newly completed UTF-8 text piece
    fn complete(&mut self, prompt: Vec<u32>, n_predict: usize, budget: Option<usize>, sm: &mut sample::Sampler, n_probs: usize, stop: &[String], on_piece: &mut dyn FnMut(&str, usize, f64, f64) -> bool) -> Value {
        let t0 = std::time::Instant::now();
        let mut lg = self.feed(&prompt);
        let t1 = t0.elapsed().as_secs_f64();
        let (mut out, mut probs, mut stype, mut shown) = (Vec::new(), Vec::new(), "limit", 0usize);
        let mut text = String::new(); let mut alive = true; let mut ttft = 0f64;
        // E1-52: pieces carry (generated tokens, prompt s, generation s) for live timings; on_piece false = client disconnected -> stop (cancellation)
        // E1-26c DEER (arXiv 2504.15895, adapted): while thinking, at each new paragraph (>= 32 tokens after the last probe) probe a trial
        // answer; if its confidence (geometric mean of max softmax) > λ, end thinking there. CROC_DEER=λ (default 0.95), 0 = off.
        let lam: f64 = std::env::var("CROC_DEER").ok().and_then(|v| v.parse().ok()).unwrap_or(0.95);
        let te = self.t.id("</think>"); let mut lastp = 0usize; let mut clp = 0f64;
        let gr = |l: &[f32]| l.iter().enumerate().fold((0, f32::NEG_INFINITY), |a, (i, &v)| if v > a.1 { (i, v) } else { a }).0;
        let pm = |l: &[f32]| { let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max); 1.0 / l.iter().map(|&v| ((v - m) as f64).exp()).sum::<f64>() };
        for _ in 0..n_predict {
            if lam > 0.0 && budget.is_some() && te.map_or(false, |t| !out.contains(&t)) && out.len() >= lastp + 32 && text.ends_with("\n\n") {
                lastp = out.len(); let snap = engine::Snap::of(&self.st);
                let mut l2 = self.e.eval(&self.t.encode("\n\n**Final Answer**\n\\boxed{"), &mut self.st, &mut |_, _, _| {});
                let (mut lp, mut k) = (0f64, 0usize);
                for _ in 0..12 { let y = gr(&l2) as u32; if self.stops.contains(&y) || String::from_utf8_lossy(&self.t.decode(&[y])).contains('}') { break; }
                    lp += pm(&l2).ln(); k += 1; l2 = self.e.step(y, &mut self.st, &mut |_, _| {}); }
                snap.restore(&mut self.st);
                if k > 0 && (lp / k as f64).exp() > lam { let f = self.t.encode("\n</think>\n\n"); lg = self.e.eval(&f, &mut self.st, &mut |_, _, _| {}); self.hist.extend(&f); out.extend(&f); }
            }
            // thinking budget (E1-20, s1 budget forcing): after `budget` tokens without </think>, force the Qwen3 early-stop sentence + </think>
            if let (Some(b), Some(te)) = (budget, self.t.id("</think>")) { if out.len() == b && !out.contains(&te) {
                let f = self.t.encode("\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n");
                lg = self.e.eval(&f, &mut self.st, &mut |_, _, _| {}); self.hist.extend(&f); out.extend(&f); } }
            clp += pm(&lg).ln(); // E1-56 answer confidence (geometric mean of max softmax over generated tokens)
            let pick = sm.pick(&lg, &self.hist);
            if n_probs > 0 { let lp = sample::logsm(&lg);
                probs.push(json!({"id": pick, "logprob": lp[pick], "top_logprobs": sample::topk(&lp, n_probs).iter().map(|&i| json!({"id": i, "token": String::from_utf8_lossy(&self.t.decode(&[i as u32])), "logprob": lp[i]})).collect::<Vec<_>>()})); }
            if self.stops.contains(&(pick as u32)) { stype = "eos"; break; }
            out.push(pick as u32);
            let s = self.t.decode(&out); let valid = match std::str::from_utf8(&s) { Ok(v) => v.len(), Err(er) => er.valid_up_to() };
            text = String::from_utf8_lossy(&s[..valid]).into_owned();
            if let Some(p) = stop.iter().filter_map(|w| text.find(w.as_str())).min() { text.truncate(p); stype = "word"; if p > shown { on_piece(&text[shown..p], out.len(), t1, t0.elapsed().as_secs_f64() - t1); } break; }
            // hold back a possible stop-word prefix at the end
            let hold = stop.iter().map(|w| (1..w.len()).rev().find(|&k| text.ends_with(&w[..k])).unwrap_or(0)).max().unwrap_or(0);
            if valid - hold > shown && text.is_char_boundary(valid - hold) { if ttft == 0.0 { ttft = t0.elapsed().as_secs_f64(); } alive = on_piece(&text[shown..valid - hold], out.len(), t1, t0.elapsed().as_secs_f64() - t1); shown = valid - hold; }
            if !alive { stype = "cancelled"; break; }
            self.hist.push(pick as u32);
            lg = self.e.step(pick as u32, &mut self.st, &mut |_, _| {});
        }
        if stype == "limit" && text.len() > shown { on_piece(&text[shown..], out.len(), t1, t0.elapsed().as_secs_f64() - t1); }
        let t2 = t0.elapsed().as_secs_f64() - t1;
        json!({"content": text, "tokens": out, "tokens_predicted": out.len(), "tokens_evaluated": prompt.len(), "stop": true, "stop_type": stype,
               "completion_probabilities": probs, "conf": (clp / (out.len() + usize::from(stype == "eos")).max(1) as f64).exp(), "timings": {"prompt_n": prompt.len(), "prompt_ms": t1 * 1e3, "predicted_n": out.len(), "predicted_ms": t2 * 1e3,
               "predicted_per_second": out.len() as f64 / t2.max(1e-9), "ttft_ms": ttft * 1e3, "total_ms": (t1 + t2) * 1e3, "n_ctx": 32768}})
    }
    /// one greedy no-think model call with `block` as system message; the recurrent state after each distinct block is kept as a snapshot
    /// (as in croc.rs server mode, Q10-6), so a block is evaluated once per process. Returns (text, generated tokens).
    fn ask(&mut self, block: &str, user: &str) -> (String, usize) {
        let sys = self.t.encode(&format!("<|im_start|>system\n{block}<|im_end|>\n"));
        match self.snaps.iter().find(|(k, _)| *k == sys) { Some((_, st)) => { self.st = st.clone(); self.hist = sys.clone(); }
            None => { self.st.reset(); self.hist.clear(); self.feed(&sys); self.snaps.push((sys.clone(), self.st.clone())); } }
        let mut toks = sys; toks.extend(self.t.encode(&format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")));
        let mut g = sample::Sampler { temp: 0.0, top_k: 1, top_p: 1.0, rep: 1.0, rep_n: 0, rng: 1 };
        let r = self.complete(toks, 256, None, &mut g, 0, &[], &mut |_, _, _, _| true);
        let out = r["content"].as_str().unwrap_or("").to_string();
        eprintln!("crocsrv-formal: [{}…] -> {}", block.chars().take(40).collect::<String>(), out.replace('\n', " ⏎ "));
        (out, r["tokens_predicted"].as_u64().unwrap_or(0) as usize)
    }
    /// E1-58: dual formalization (F1/F2, pipeline::Solver) plus the Q13-23 backward check before anything is accepted or stored. Each text
    /// number both programs use (at most 3) is replaced by x; the model is told the candidate answer and writes a program for x; the exact
    /// calculator must return the masked number. Veto if fewer than half pass (Q13-23 veto rule; the cap of 3 masks bounds the cost).
    /// Returns (value, source, (backward passed, tried), model tokens).
    fn verified(&mut self, sv: &mut crocmonster::pipeline::Solver, task: &str) -> (Option<crocmonster::calc::Q>, crocmonster::pipeline::Source, (usize, usize), usize) {
        let ntr = std::cell::Cell::new(0usize); let me = std::cell::RefCell::new(self); let mut bwn = (0usize, 0usize);
        let (v, src) = sv.answer_checked(task, &mut |p| { let block = p.strip_prefix(task).unwrap_or(p).trim_start().to_string(); let (o, k) = me.borrow_mut().ask(&block, task); ntr.set(ntr.get() + k); o },
            &mut |c, unused| { let mut m = me.borrow_mut(); let (mut ok, mut tried) = (0usize, 0usize);
                for (s0, e0) in crocmonster::formal::number_spans(task) { if tried == 3 { break; }
                    let Some(n) = crocmonster::calc::evaluate(&task[s0..e0]) else { continue }; if unused.contains(&n) { continue; }
                    let user = format!("{}x{} The answer to the question is {c}.", &task[..s0], &task[e0..]);
                    let (o, k) = m.ask(&format!("{} {}", crocmonster::pipeline::SYNTAX, crocmonster::pipeline::BWEX), &user); ntr.set(ntr.get() + k);
                    tried += 1; if crocmonster::pipeline::formalize(&user, &o).value == Some(n) { ok += 1; } }
                bwn = (ok, tried); tried == 0 || 2 * ok >= tried });
        (v, src, bwn, ntr.get())
    }
    /// E1-59: dual formalization only (the validated Q13 route, no unvalidated backward check). Returns (value, source, model tokens).
    fn formal_only(&mut self, sv: &mut crocmonster::pipeline::Solver, task: &str) -> (Option<crocmonster::calc::Q>, crocmonster::pipeline::Source, usize) {
        let mut nt = 0usize;
        let (v, src) = sv.answer(task, &mut |p| { let block = p.strip_prefix(task).unwrap_or(p).trim_start().to_string(); let (o, k) = self.ask(&block, task); nt += k; o });
        (v, src, nt)
    }
    fn handle(&mut self, path: &str, body: &Value, c: &mut std::net::TcpStream) -> Option<Value> {
        Some(match path {
            "/health" => json!({"status": "ok"}),
            "/props" | "/v1/props" => json!({"model_name": model_id(), "model_path": model_id(), "n_ctx": 32768, "build_info": "crocsrv (CrocMonster E1)", "modalities": {"vision": false, "audio": false},
                "default_generation_settings": {"n_ctx": 32768, "params": {"temperature": 0.8, "top_k": 40, "top_p": 0.95}}, "total_slots": 1}),
            "/v1/models" => json!({"object": "list", "data": [{"id": model_id(), "object": "model", "owned_by": "crocmonster"}]}),
            "/tokenize" => json!({"tokens": self.t.encode(body["content"].as_str().unwrap_or(""))}),
            "/detokenize" => { let ids: Vec<u32> = body["tokens"].as_array().map(|a| a.iter().filter_map(|v| v.as_u64()).map(|v| v as u32).collect()).unwrap_or_default();
                               json!({"content": String::from_utf8_lossy(&self.t.decode(&ids))}) }
            "/completion" | "/v1/chat/completions" => {
                let chat = path != "/completion";
                // E1-53: persistent verified capabilities (Q12/Q13 pipeline, RustedDuck store CROC_CAPDIR) before any neural computation.
                // Stored template -> exact answer with 0 model tokens; "/prüfe <Aufgabe>" -> two independent formalizations by the model, checked by the exact calculator, learned on agreement.
                let ts = std::time::Instant::now();
                let mut pre_tok = 0usize; let mut math_info = Value::Null; let mut pre: Option<(String, String)> = if !chat { None } else { self.cap.take().and_then(|mut sv| {
                    let last = body["messages"].as_array().and_then(|a| a.iter().rev().find(|m| m["role"] == "user")).and_then(|m| m["content"].as_str()).unwrap_or("").to_string();
                    let (check, task) = match last.strip_prefix("/prüfe").or(last.strip_prefix("/pruefe")) { Some(t) => (true, t.trim().to_string()), None => (false, last.trim().to_string()) };
                    let mut ntok = 0usize;
                    let r = if !task.chars().any(|c| c.is_ascii_digit()) { None } else if let Some(v) = sv.lookup(&task).or_else(|| task.rfind('?').and_then(|i| sv.lookup(&task[..=i]))) { // stored tasks end at the question; "Antworte nur mit der Zahl." etc. is not part of the class
                        { math_info = json!({"value": v.to_string(), "source": "Capability", "model_tokens": 0, "sql": sv.last_sql});
                        Some((format!("**{v}**"), format!("aus geprüfter, gespeicherter Fähigkeit, berechnet in RustedDuck (SQL) · 0 Modell-Token · {:.0} ms", ts.elapsed().as_secs_f64() * 1e3))) } } else if check {
                        let (v, src, bwn, nt) = self.verified(&mut sv, &task); ntok += nt;
                        let s = ts.elapsed().as_secs_f64(); let kept = if sv.lookup(&task).is_some() { "als Fähigkeit gespeichert" } else { "als Kandidat vorgemerkt (gespeichert, sobald eine zweite Aufgabe derselben Art übereinstimmt)" };
                        Some(match (v, src) { (Some(v), crocmonster::pipeline::Source::Model { calls }) => (format!("**{v}**"), format!("geprüft: {calls} unabhängige Formalisierungen exakt nachgerechnet und übereinstimmend, Rückwärtsprobe {}/{} bestanden; {kept} · {ntok} Modell-Token · {s:.1} s", bwn.0, bwn.1)),
                            (Some(v), _) => (format!("**{v}**"), format!("aus geprüfter Fähigkeit · {s:.1} s")),
                            (None, src) => (if bwn.1 > 0 { format!("Keine geprüfte Lösung: die Formalisierungen stimmen überein, aber die Rückwärtsprobe bestätigt nur {}/{} der eingesetzten Zahlen. Ich antworte deshalb nicht mit einer ungeprüften Zahl.", bwn.0, bwn.1) } else { "Keine geprüfte Lösung: die unabhängigen Formalisierungen stimmen nicht überein. Ich antworte deshalb nicht mit einer ungeprüften Zahl.".into() }, format!("{src:?} · {ntok} Modell-Token · {s:.1} s")) }) }
                    else if std::env::var("CROC_MATH").map(|v| v != "0").unwrap_or(true) && math_task(&cut(&task)) {
                        // E1-59 separation (TC repair 2026-12-29): a computational task is never computed by the language model. The model writes two
                        // independent programs (pipeline::Solver F1/F2), RustedDuck executes each as SQL (sqlexec), the dual check accepts; the model's
                        // only job is the translation. No neural fallback: without a verified result the answer says so. CROC_MATH=0 = previous behaviour.
                        let t = cut(&task); let (v, src, nt) = self.formal_only(&mut sv, &t); ntok += nt; let s = ts.elapsed().as_secs_f64();
                        math_info = json!({"value": v.map(|q| q.to_string()), "source": format!("{src:?}"), "model_tokens": nt, "sql": sv.last_sql, "s": s});
                        eprintln!("crocsrv-math: {math_info}");
                        Some(match v { Some(v) => (format!("**{v}**"), format!("berechnet in RustedDuck (SQL), zwei unabhängige Formalisierungen übereinstimmend ({src:?}) · {nt} Modell-Token · {s:.1} s")),
                            None => ("Keine geprüfte Lösung: die Aufgabe ließ sich nicht in zwei übereinstimmende, in RustedDuck ausführbare Rechenprogramme übersetzen. Ich antworte deshalb nicht mit einer ungeprüften Zahl.".into(), format!("{src:?} · {nt} Modell-Token · {s:.1} s")) }) }
                    else { None };
                    pre_tok = ntok; self.cap = Some(sv); r }) };
                let think = body["enable_thinking"].as_bool().or(body["chat_template_kwargs"]["enable_thinking"].as_bool()).unwrap_or(chat && std::env::var("CROC_THINK").map(|v| v != "0").unwrap_or(true)); // E1-23: thinking on by default for chat (29/30 vs 25/30, E1-17); CROC_THINK=0 restores off
                let explicit = !body["enable_thinking"].is_null() || !body["chat_template_kwargs"]["enable_thinking"].is_null();
                let adapt: Option<f64> = if chat && think && !explicit && pre.is_none() { std::env::var("CROC_ADAPT").ok().and_then(|v| v.parse().ok()) } else { None };
                let mut conv_end = 0usize; let mut adapt_note = String::new();
                let prompt: Vec<u32> = if chat {
                    let mut s = String::new();
                    for m in body["messages"].as_array().cloned().unwrap_or_default() { let c = m["content"].as_str().unwrap_or(""); let c = c.split(STATS).next().unwrap_or(c).trim_end(); // E1-52: our stats footer is not context
                        s += &format!("<|im_start|>{}\n{}<|im_end|>\n", m["role"].as_str().unwrap_or("user"), c); }
                    // thinking (intelligence lever, owner 2026-12-26): "enable_thinking": true or chat_template_kwargs.enable_thinking; default off (empty think block)
                    s += "<|im_start|>assistant\n"; conv_end = self.t.encode(&s).len(); // "<think>" is a special token, so this boundary tokenizes the same alone and in the full prompt
                    s += if think { "<think>\n" } else { "<think>\n\n</think>\n\n" }; self.t.encode(&s)
                } else if let Some(a) = body["prompt"].as_array() { a.iter().filter_map(|v| v.as_u64()).map(|v| v as u32).collect() } else { self.t.encode(body["prompt"].as_str().unwrap_or("")) };
                let g = |k: &str, d: f64| body[k].as_f64().unwrap_or(d);
                let n = body["n_predict"].as_u64().or(body["max_tokens"].as_u64()).unwrap_or(if think { 1024 } else { 128 }) as usize;
                let stop: Vec<String> = match &body["stop"] { Value::String(s) => vec![s.clone()], Value::Array(a) => a.iter().filter_map(|v| v.as_str().map(String::from)).collect(), _ => vec![] };
                let mut sm = sample::Sampler { temp: g("temperature", 0.8) as f32, top_k: g("top_k", 40.0) as usize, top_p: g("top_p", 0.95) as f32, rep: g("repeat_penalty", 1.0) as f32, rep_n: 64, rng: g("seed", 42.0) as u64 | 1 };
                let stream = body["stream"].as_bool().unwrap_or(false);
                if stream { let _ = write!(c, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"); }
                // E1-56 adaptive thinking (CROC_ADAPT=τ): answer greedily without thinking first (silent, ≤ 48 tokens); keep that answer if its
                // confidence ≥ τ, otherwise restore the state at the conversation boundary and think. User-set enable_thinking is never overridden.
                let mut probe: Option<Value> = None; let mut prompt = prompt; let mut adapt_info = Value::Null;
                if let Some(tau) = adapt {
                    // one eval over the whole no-think prompt (E1-56b: a separate eval of the conversation prefix for a snapshot read the
                    // experts twice, ~1 s per query); on rejection the think prompt is evaluated afresh (only for the ~20 % that think anyway)
                    let mut toks = prompt[..conv_end].to_vec(); toks.extend(self.t.encode("<think>\n\n</think>\n\n"));
                    let mut g = sample::Sampler { temp: 0.0, top_k: 1, top_p: 1.0, rep: 1.0, rep_n: 0, rng: 1 };
                    let r0 = self.complete(toks.clone(), 48, None, &mut g, 0, &stop, &mut |_, _, _, _| true);
                    let cf = r0["conf"].as_f64().unwrap_or(0.0);
                    adapt_info = json!({"tau": tau, "conf": cf, "probe": r0["content"], "probe_tokens": r0["tokens_predicted"], "probe_ms": r0["timings"]["total_ms"], "thought": cf < tau});
                    if cf >= tau { adapt_note = format!(" · adaptiv: ohne Denken (Konfidenz {cf:.3} ≥ {tau})");
                        if r0["stop_type"] == "limit" { toks.extend(r0["tokens"].as_array().unwrap().iter().filter_map(|v| v.as_u64()).map(|v| v as u32)); }
                        prompt = toks; probe = Some(r0); }
                    else { adapt_note = format!(" · adaptiv: mit Denken (Konfidenz ohne Denken {cf:.3} < {tau})");
                    }
                }
                let mut cc = c.try_clone().unwrap();
                let mut first = think && pre.is_none() && probe.is_none(); let model = model_id();
                let mut emit = |p: &str, n: usize, tp: f64, tg: f64| -> bool { if !stream { return true; }
                    let p = if first { first = false; format!("<think>\n{p}") } else { p.to_string() }; // webui parses <think>…</think> in content
                    let tm = json!({"prompt_n": 0, "prompt_ms": tp * 1e3, "predicted_n": n, "predicted_ms": tg * 1e3, "n_ctx": 32768});
                    let ev = if chat { json!({"object": "chat.completion.chunk", "model": model, "choices": [{"index": 0, "delta": {"content": p}, "finish_reason": null}], "timings": tm}) } else { json!({"content": p, "stop": false}) };
                    write!(cc, "data: {ev}\n\n").and_then(|_| cc.flush()).is_ok() };
                let r = if let Some(r0) = probe.take() { let txt = r0["content"].as_str().unwrap_or("").to_string(); let tm0 = &r0["timings"];
                    let tvis = ts.elapsed().as_secs_f64() * 1e3; // the probe is silent: the user sees its text only now
                    emit(&txt, r0["tokens_predicted"].as_u64().unwrap_or(0) as usize, tm0["prompt_ms"].as_f64().unwrap_or(0.) / 1e3, tm0["predicted_ms"].as_f64().unwrap_or(0.) / 1e3);
                    if r0["stop_type"] == "limit" { let mut r1 = self.complete(prompt, n.saturating_sub(48), None, &mut sm, 0, &stop, &mut emit);
                        r1["content"] = json!(format!("{txt}{}", r1["content"].as_str().unwrap_or(""))); let n0 = r0["tokens_predicted"].as_u64().unwrap_or(0); let n1 = r1["tokens_predicted"].as_u64().unwrap_or(0);
                        r1["tokens_predicted"] = json!(n0 + n1); r1["timings"]["total_ms"] = json!(ts.elapsed().as_secs_f64() * 1e3); r1["timings"]["ttft_ms"] = json!(tvis);
                        r1["timings"]["predicted_per_second"] = json!((n0 + n1) as f64 / (ts.elapsed().as_secs_f64() - tm0["prompt_ms"].as_f64().unwrap_or(0.) / 1e3).max(1e-9)); r1 }
                    else { let mut r0 = r0; r0["timings"]["total_ms"] = json!(ts.elapsed().as_secs_f64() * 1e3); r0["timings"]["ttft_ms"] = json!(tvis); r0 } }
                else if let Some((txt, _)) = &pre { let s = ts.elapsed().as_secs_f64(); emit(txt, 0, 0.0, s);
                    json!({"content": txt, "tokens": [], "tokens_predicted": pre_tok, "tokens_evaluated": 0, "stop": true, "stop_type": "eos", "timings": {"prompt_n": 0, "prompt_ms": 0.0, "predicted_n": 0, "predicted_ms": s * 1e3, "predicted_per_second": 0.0, "ttft_ms": s * 1e3, "total_ms": s * 1e3, "n_ctx": 32768}}) } else { self.complete(prompt, n, if think { Some(body["thinking_budget"].as_u64().map(|v| v as usize).unwrap_or(n.saturating_sub(96))) } else { None }, &mut sm, body["n_probs"].as_u64().unwrap_or(0) as usize, &stop, &mut emit) };
                let fin = if r["stop_type"] == "limit" { "length" } else { "stop" };
                let cancelled = r["stop_type"] == "cancelled";
                // E1-52 stats footer (owner: TTFT, speed, total time, token count visible in the chat); stripped from later prompts
                let tm = &r["timings"]; let foot = format!("{STATS}{:.1} s bis zum ersten Token · {:.2} Tok/s · {} Tokens · {:.1} s gesamt · {}", tm["ttft_ms"].as_f64().unwrap_or(0.) / 1e3,
                    tm["predicted_per_second"].as_f64().unwrap_or(0.), r["tokens_predicted"], tm["total_ms"].as_f64().unwrap_or(0.) / 1e3, model_id());
                let foot = match &pre { Some((_, f)) => format!("{STATS}{f}"), None => format!("{foot}{adapt_note}") };
                let msg = { let t = r["content"].as_str().unwrap_or("").to_string(); match (think, t.split_once("</think>")) {
                    (true, Some((rs, ct))) => json!({"role": "assistant", "reasoning_content": rs.trim(), "content": ct.trim_start()}), _ => json!({"role": "assistant", "content": t}) } };
                let res = if chat { json!({"object": "chat.completion", "model": model_id(), "choices": [{"index": 0, "finish_reason": fin,
                       "message": msg}], "usage": {"prompt_tokens": r["tokens_evaluated"], "completion_tokens": r["tokens_predicted"]}, "timings": r["timings"], "adapt": adapt_info, "math": math_info}) } else { r };
                eprintln!("crocsrv: {} prompt {} tok, {} tok generated, {}", res["timings"], res["usage"], "", foot.trim());
                if stream {
                    if chat && !cancelled { let ev = json!({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": foot}, "finish_reason": null}]}); let _ = write!(c, "data: {ev}\n\n"); }
                    let last = if chat { json!({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": fin}], "timings": res["timings"]}) } else { let mut v = res.clone(); v["content"] = json!(""); v };
                    let _ = write!(c, "data: {last}\n\ndata: [DONE]\n\n"); return None;
                }
                res
            }
            _ => json!({"error": "not found"}),
        })
    }
}

const STATS: &str = "\n\n---\n⏱ ";
fn model_id() -> String { std::env::var("CROC_MODEL_ID").unwrap_or("qwen3.6-35b-a3b-croc".into()) }
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let port = a.get(2).map(|s| s.as_str()).unwrap_or("8097");
    let t = tok::Tok::load(&a[1]);
    let stops = [t.eos].into_iter().chain(t.id("<|im_end|>")).chain(t.id("<|endoftext|>")).collect();
    let cap = std::env::var("CROC_CAPDIR").ok().map(|d| crocmonster::pipeline::Solver::open(&d).expect("capability store CROC_CAPDIR"));
    let mut s = Srv { e: engine::Engine::load(&a[1]), t, st: engine::State::new(), hist: Vec::new(), stops, cap, snaps: Vec::new() };
    let l = std::net::TcpListener::bind(format!("127.0.0.1:{port}")).unwrap();
    eprintln!("crocsrv: listening on 127.0.0.1:{port}");
    for c in l.incoming() {
        let Ok(mut c) = c else { continue };
        let mut r = BufReader::new(c.try_clone().unwrap());
        let mut line = String::new(); if r.read_line(&mut line).is_err() { continue; }
        let path = line.split(' ').nth(1).unwrap_or("/").to_string();
        let (mut len, mut auth) = (0usize, String::new());
        loop { let mut h = String::new(); if r.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" { break; }
               let hl = h.to_ascii_lowercase(); if let Some(v) = hl.strip_prefix("content-length:") { len = v.trim().parse().unwrap_or(0); }
               if hl.starts_with("authorization:") { auth = h[14..].trim().trim_start_matches("Bearer ").trim().to_string(); } }
        let path = path.split('?').next().unwrap_or("/").to_string();
        // E1-52: GET / serves the llama.cpp web UI (MIT, CROC_WEBUI = index.html.gz); every API path needs CROC_KEY as Bearer token when set
        if path == "/" || path == "/index.html" { match std::fs::read(std::env::var("CROC_WEBUI").unwrap_or("/root/q4/ext/ik_llama.cpp/examples/server/public/index.html.gz".into())) {
            Ok(g) => { let _ = write!(c, "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Encoding: gzip\r\nContent-Length: {}\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n", g.len()); let _ = c.write_all(&g); }
            Err(_) => { let _ = write!(c, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"); } } continue; }
        if let Ok(k) = std::env::var("CROC_KEY") { if path != "/health" && auth != k { let m = "{\"error\":{\"code\":401,\"message\":\"Invalid API Key\",\"type\":\"authentication_error\"}}";
            let _ = write!(c, "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{m}", m.len()); continue; } }
        let mut b = vec![0u8; len]; let _ = r.read_exact(&mut b);
        let body: Value = serde_json::from_slice(&b).unwrap_or(json!({}));
        if let Some(v) = s.handle(&path, &body, &mut c) { let out = v.to_string();
            let _ = write!(c, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{out}", out.len()); }
    }
}

/// E1-59: a computational task for the exact notation: at least two numbers in the text and no clock time (the notation has no time-of-day type).
fn cut(t: &str) -> String { t.rfind('?').map(|i| t[..=i].to_string()).unwrap_or_else(|| t.to_string()) }

fn math_task(t: &str) -> bool {
    let b = t.as_bytes();
    let clock = b.windows(4).any(|w| w[0].is_ascii_digit() && w[1] == b':' && w[2].is_ascii_digit() && w[3].is_ascii_digit());
    crocmonster::formal::numbers(t).len() >= 2 && !clock
}
