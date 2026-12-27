//! E1 server: own engine (tools/engine.rs) + tokenizer (tools/tok.rs) behind a small llama-server compatible HTTP API.
//!   crocsrv model.gguf [port=8097]
//! GET /health; POST /tokenize {content}; /detokenize {tokens}; /completion {prompt: str|[ids], n_predict, temperature, top_k, top_p, seed, n_probs, stop,
//! repeat_penalty, stream}; POST /v1/chat/completions {messages, max_tokens, temperature, stream} (Qwen chat format; enable_thinking, thinking_budget = forced </think> after N tokens).
//! stream=true answers with server-sent events (llama-server "data: {content}" / OpenAI chat.completion.chunk, then [DONE]).
//! Prompt cache: the recurrent state of the previous request is reused when the new prompt extends its token history.
// ponytail: one request at a time; add a worker queue when several clients must be served concurrently.
#[path = "../tools/engine.rs"] mod engine;
#[path = "../tools/tok.rs"] mod tok;
#[path = "../tools/sample.rs"] mod sample;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};

struct Srv { e: engine::Engine, t: tok::Tok, st: engine::State, hist: Vec<u32>, stops: Vec<u32> }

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
    fn complete(&mut self, prompt: Vec<u32>, n_predict: usize, budget: Option<usize>, sm: &mut sample::Sampler, n_probs: usize, stop: &[String], on_piece: &mut dyn FnMut(&str)) -> Value {
        let t0 = std::time::Instant::now();
        let mut lg = self.feed(&prompt);
        let t1 = t0.elapsed().as_secs_f64();
        let (mut out, mut probs, mut stype, mut shown) = (Vec::new(), Vec::new(), "limit", 0usize);
        let mut text = String::new();
        // E1-26c DEER (arXiv 2504.15895, adapted): while thinking, at each new paragraph (>= 32 tokens after the last probe) probe a trial
        // answer; if its confidence (geometric mean of max softmax) > λ, end thinking there. CROC_DEER=λ (default 0.95), 0 = off.
        let lam: f64 = std::env::var("CROC_DEER").ok().and_then(|v| v.parse().ok()).unwrap_or(0.95);
        let te = self.t.id("</think>"); let mut lastp = 0usize;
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
            let pick = sm.pick(&lg, &self.hist);
            if n_probs > 0 { let lp = sample::logsm(&lg);
                probs.push(json!({"id": pick, "logprob": lp[pick], "top_logprobs": sample::topk(&lp, n_probs).iter().map(|&i| json!({"id": i, "token": String::from_utf8_lossy(&self.t.decode(&[i as u32])), "logprob": lp[i]})).collect::<Vec<_>>()})); }
            if self.stops.contains(&(pick as u32)) { stype = "eos"; break; }
            out.push(pick as u32);
            let s = self.t.decode(&out); let valid = match std::str::from_utf8(&s) { Ok(v) => v.len(), Err(er) => er.valid_up_to() };
            text = String::from_utf8_lossy(&s[..valid]).into_owned();
            if let Some(p) = stop.iter().filter_map(|w| text.find(w.as_str())).min() { text.truncate(p); stype = "word"; if p > shown { on_piece(&text[shown..p]); } break; }
            // hold back a possible stop-word prefix at the end
            let hold = stop.iter().map(|w| (1..w.len()).rev().find(|&k| text.ends_with(&w[..k])).unwrap_or(0)).max().unwrap_or(0);
            if valid - hold > shown && text.is_char_boundary(valid - hold) { on_piece(&text[shown..valid - hold]); shown = valid - hold; }
            self.hist.push(pick as u32);
            lg = self.e.step(pick as u32, &mut self.st, &mut |_, _| {});
        }
        if stype == "limit" && text.len() > shown { on_piece(&text[shown..]); }
        let t2 = t0.elapsed().as_secs_f64() - t1;
        json!({"content": text, "tokens": out, "tokens_predicted": out.len(), "tokens_evaluated": prompt.len(), "stop": true, "stop_type": stype,
               "completion_probabilities": probs, "timings": {"prompt_n": prompt.len(), "prompt_ms": t1 * 1e3, "predicted_n": out.len(), "predicted_ms": t2 * 1e3,
               "predicted_per_second": out.len() as f64 / t2.max(1e-9)}})
    }
    fn handle(&mut self, path: &str, body: &Value, c: &mut std::net::TcpStream) -> Option<Value> {
        Some(match path {
            "/health" => json!({"status": "ok"}),
            "/tokenize" => json!({"tokens": self.t.encode(body["content"].as_str().unwrap_or(""))}),
            "/detokenize" => { let ids: Vec<u32> = body["tokens"].as_array().map(|a| a.iter().filter_map(|v| v.as_u64()).map(|v| v as u32).collect()).unwrap_or_default();
                               json!({"content": String::from_utf8_lossy(&self.t.decode(&ids))}) }
            "/completion" | "/v1/chat/completions" => {
                let chat = path != "/completion";
                let think = body["enable_thinking"].as_bool().or(body["chat_template_kwargs"]["enable_thinking"].as_bool()).unwrap_or(chat && std::env::var("CROC_THINK").map(|v| v != "0").unwrap_or(true)); // E1-23: thinking on by default for chat (29/30 vs 25/30, E1-17); CROC_THINK=0 restores off
                let prompt: Vec<u32> = if chat {
                    let mut s = String::new();
                    for m in body["messages"].as_array().cloned().unwrap_or_default() { s += &format!("<|im_start|>{}\n{}<|im_end|>\n", m["role"].as_str().unwrap_or("user"), m["content"].as_str().unwrap_or("")); }
                    // thinking (intelligence lever, owner 2026-12-26): "enable_thinking": true or chat_template_kwargs.enable_thinking; default off (empty think block)
                    s += if think { "<|im_start|>assistant\n<think>\n" } else { "<|im_start|>assistant\n<think>\n\n</think>\n\n" }; self.t.encode(&s)
                } else if let Some(a) = body["prompt"].as_array() { a.iter().filter_map(|v| v.as_u64()).map(|v| v as u32).collect() } else { self.t.encode(body["prompt"].as_str().unwrap_or("")) };
                let g = |k: &str, d: f64| body[k].as_f64().unwrap_or(d);
                let n = body["n_predict"].as_u64().or(body["max_tokens"].as_u64()).unwrap_or(if think { 1024 } else { 128 }) as usize;
                let stop: Vec<String> = match &body["stop"] { Value::String(s) => vec![s.clone()], Value::Array(a) => a.iter().filter_map(|v| v.as_str().map(String::from)).collect(), _ => vec![] };
                let mut sm = sample::Sampler { temp: g("temperature", 0.8) as f32, top_k: g("top_k", 40.0) as usize, top_p: g("top_p", 0.95) as f32, rep: g("repeat_penalty", 1.0) as f32, rep_n: 64, rng: g("seed", 42.0) as u64 | 1 };
                let stream = body["stream"].as_bool().unwrap_or(false);
                if stream { let _ = write!(c, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"); }
                let mut cc = c.try_clone().unwrap();
                let mut emit = |p: &str| if stream {
                    let ev = if chat { json!({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": p}, "finish_reason": null}]}) } else { json!({"content": p, "stop": false}) };
                    let _ = write!(cc, "data: {ev}\n\n"); let _ = cc.flush(); };
                let r = self.complete(prompt, n, if think { Some(body["thinking_budget"].as_u64().map(|v| v as usize).unwrap_or(n.saturating_sub(96))) } else { None }, &mut sm, body["n_probs"].as_u64().unwrap_or(0) as usize, &stop, &mut emit);
                let fin = if r["stop_type"] == "limit" { "length" } else { "stop" };
                let msg = { let t = r["content"].as_str().unwrap_or("").to_string(); match (think, t.split_once("</think>")) {
                    (true, Some((rs, ct))) => json!({"role": "assistant", "reasoning_content": rs.trim(), "content": ct.trim_start()}), _ => json!({"role": "assistant", "content": t}) } };
                let res = if chat { json!({"object": "chat.completion", "model": "qwen3.6-35b-a3b-croc", "choices": [{"index": 0, "finish_reason": fin,
                       "message": msg}], "usage": {"prompt_tokens": r["tokens_evaluated"], "completion_tokens": r["tokens_predicted"]}, "timings": r["timings"]}) } else { r };
                if stream {
                    let last = if chat { json!({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": fin}], "timings": res["timings"]}) } else { let mut v = res.clone(); v["content"] = json!(""); v };
                    let _ = write!(c, "data: {last}\n\ndata: [DONE]\n\n"); return None;
                }
                res
            }
            _ => json!({"error": "not found"}),
        })
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let port = a.get(2).map(|s| s.as_str()).unwrap_or("8097");
    let t = tok::Tok::load(&a[1]);
    let stops = [t.eos].into_iter().chain(t.id("<|im_end|>")).chain(t.id("<|endoftext|>")).collect();
    let mut s = Srv { e: engine::Engine::load(&a[1]), t, st: engine::State::new(), hist: Vec::new(), stops };
    let l = std::net::TcpListener::bind(format!("127.0.0.1:{port}")).unwrap();
    eprintln!("crocsrv: listening on 127.0.0.1:{port}");
    for c in l.incoming() {
        let Ok(mut c) = c else { continue };
        let mut r = BufReader::new(c.try_clone().unwrap());
        let mut line = String::new(); if r.read_line(&mut line).is_err() { continue; }
        let path = line.split(' ').nth(1).unwrap_or("/").to_string();
        let mut len = 0usize;
        loop { let mut h = String::new(); if r.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" { break; }
               if let Some(v) = h.to_ascii_lowercase().strip_prefix("content-length:") { len = v.trim().parse().unwrap_or(0); } }
        let mut b = vec![0u8; len]; let _ = r.read_exact(&mut b);
        let body: Value = serde_json::from_slice(&b).unwrap_or(json!({}));
        if let Some(v) = s.handle(&path, &body, &mut c) { let out = v.to_string();
            let _ = write!(c, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{out}", out.len()); }
    }
}
