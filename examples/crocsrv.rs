//! E1 server: own engine (tools/engine.rs) + tokenizer (tools/tok.rs) behind a small llama-server compatible HTTP API.
//!   crocsrv model.gguf [port=8097]
//! GET /health; POST /tokenize {content}; /detokenize {tokens}; /completion {prompt: str|[ids], n_predict, temperature, top_k, top_p, seed, n_probs, stop};
//! POST /v1/chat/completions {messages, max_tokens, temperature} (Qwen chat format, thinking off).
//! Prompt cache: the recurrent state of the previous request is reused when the new prompt extends its token history.
// ponytail: one request at a time, no streaming; add a worker queue / SSE when several clients or live output matter.
#[path = "../tools/engine.rs"] mod engine;
#[path = "../tools/tok.rs"] mod tok;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};

struct Srv { e: engine::Engine, t: tok::Tok, st: engine::State, hist: Vec<u32>, stops: Vec<u32> }

fn logsm(lg: &[f32]) -> Vec<f32> { let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max); let z = lg.iter().map(|v| ((v - mx) as f64).exp()).sum::<f64>().ln() as f32 + mx; lg.iter().map(|v| v - z).collect() }

impl Srv {
    fn feed(&mut self, toks: &[u32]) -> Vec<f32> {
        let keep = self.hist.len() <= toks.len() && toks[..self.hist.len()] == self.hist[..] && self.hist.len() < toks.len();
        if !keep { self.st.reset(); self.hist.clear(); }
        let mut lg = Vec::new();
        for &t in &toks[self.hist.len()..] { lg = self.e.step(t, &mut self.st, &mut |_, _| {}); }
        self.hist = toks.to_vec();
        lg
    }
    fn complete(&mut self, prompt: Vec<u32>, n_predict: usize, temp: f32, top_k: usize, top_p: f32, seed: u64, n_probs: usize, stop: &[String]) -> Value {
        let t0 = std::time::Instant::now();
        let mut lg = self.feed(&prompt);
        let t1 = t0.elapsed().as_secs_f64();
        let (mut out, mut probs, mut rng, mut stype) = (Vec::new(), Vec::new(), seed | 1, "limit");
        let mut text = Vec::new();
        for _ in 0..n_predict {
            let lp = logsm(&lg);
            let mut idx: Vec<usize> = (0..lp.len()).collect();
            idx.select_nth_unstable_by(top_k.max(n_probs).max(1) - 1, |&a, &b| lp[b].partial_cmp(&lp[a]).unwrap());
            idx.truncate(top_k.max(n_probs).max(1)); idx.sort_by(|&a, &b| lp[b].partial_cmp(&lp[a]).unwrap());
            let pick = if temp <= 0.0 { idx[0] } else {
                let c = &idx[..top_k.max(1).min(idx.len())];
                let w: Vec<f64> = c.iter().map(|&i| ((lp[i] - lp[c[0]]) as f64 / temp as f64).exp()).collect();
                let z: f64 = w.iter().sum(); let (mut acc, mut n) = (0.0, c.len());
                for (k, v) in w.iter().enumerate() { acc += v / z; if acc >= top_p as f64 { n = k + 1; break; } }
                let z2: f64 = w[..n].iter().sum();
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                let mut r = (rng >> 11) as f64 / (1u64 << 53) as f64 * z2; let mut k = 0;
                while k + 1 < n && r >= w[k] { r -= w[k]; k += 1; } c[k] };
            if n_probs > 0 { probs.push(json!({"id": pick, "logprob": lp[pick], "top_logprobs": idx[..n_probs].iter().map(|&i| json!({"id": i, "token": String::from_utf8_lossy(&self.t.decode(&[i as u32])), "logprob": lp[i]})).collect::<Vec<_>>()})); }
            if self.stops.contains(&(pick as u32)) { stype = "eos"; break; }
            out.push(pick as u32); text = self.t.decode(&out);
            if let Some(s) = stop.iter().find(|s| String::from_utf8_lossy(&text).contains(s.as_str())) { let st = String::from_utf8_lossy(&text).into_owned(); text = st[..st.find(s.as_str()).unwrap()].as_bytes().to_vec(); stype = "word"; break; }
            let mut h = self.hist.clone(); h.push(pick as u32);
            lg = self.e.step(pick as u32, &mut self.st, &mut |_, _| {}); self.hist = h;
        }
        let t2 = t0.elapsed().as_secs_f64() - t1;
        json!({"content": String::from_utf8_lossy(&text), "tokens": out, "tokens_predicted": out.len(), "tokens_evaluated": prompt.len(), "stop": true, "stop_type": stype,
               "completion_probabilities": probs, "timings": {"prompt_s": t1, "predicted_s": t2, "predicted_per_second": out.len() as f64 / t2.max(1e-9)}})
    }
    fn handle(&mut self, path: &str, body: &Value) -> Value {
        match path {
            "/health" => json!({"status": "ok"}),
            "/tokenize" => json!({"tokens": self.t.encode(body["content"].as_str().unwrap_or(""))}),
            "/detokenize" => { let ids: Vec<u32> = body["tokens"].as_array().map(|a| a.iter().filter_map(|v| v.as_u64()).map(|v| v as u32).collect()).unwrap_or_default();
                               json!({"content": String::from_utf8_lossy(&self.t.decode(&ids))}) }
            "/completion" | "/v1/chat/completions" => {
                let chat = path != "/completion";
                let prompt: Vec<u32> = if chat {
                    let mut s = String::new();
                    for m in body["messages"].as_array().cloned().unwrap_or_default() { s += &format!("<|im_start|>{}\n{}<|im_end|>\n", m["role"].as_str().unwrap_or("user"), m["content"].as_str().unwrap_or("")); }
                    s += "<|im_start|>assistant\n<think>\n\n</think>\n\n"; self.t.encode(&s)
                } else if let Some(a) = body["prompt"].as_array() { a.iter().filter_map(|v| v.as_u64()).map(|v| v as u32).collect() } else { self.t.encode(body["prompt"].as_str().unwrap_or("")) };
                let g = |k: &str, d: f64| body[k].as_f64().unwrap_or(d);
                let n = body["n_predict"].as_u64().or(body["max_tokens"].as_u64()).unwrap_or(128) as usize;
                let stop: Vec<String> = body["stop"].as_array().map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect()).unwrap_or_default();
                let r = self.complete(prompt, n, g("temperature", 0.8) as f32, g("top_k", 40.0) as usize, g("top_p", 0.95) as f32, g("seed", 42.0) as u64, body["n_probs"].as_u64().unwrap_or(0) as usize, &stop);
                if !chat { return r; }
                json!({"object": "chat.completion", "model": "qwen3.6-35b-a3b-croc", "choices": [{"index": 0, "finish_reason": if r["stop_type"] == "limit" { "length" } else { "stop" },
                       "message": {"role": "assistant", "content": r["content"]}}], "usage": {"prompt_tokens": r["tokens_evaluated"], "completion_tokens": r["tokens_predicted"]}, "timings": r["timings"]})
            }
            _ => json!({"error": "not found"}),
        }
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
        let out = s.handle(&path, &body).to_string();
        let _ = write!(c, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{out}", out.len());
    }
}
