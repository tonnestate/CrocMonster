//! Prefill check (TC-007): time to evaluate one prompt file with CROC_CHUNK, plus an 8-token greedy continuation as a
//! correctness check across chunk sizes.   cargo run --release --example prefill -- <model.gguf> <prompt.txt>
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut m = crocmonster::e1::Llm::load("", &a[1], 0, 0, 0).expect("model");
    let toks = m.encode(&std::fs::read_to_string(&a[2]).expect("prompt"));
    let t0 = std::time::Instant::now();
    let (txt, u) = m.generate(&toks, 8, None, &mut |_| false).expect("generate");
    println!("chunk={} prompt={} prompt_ms={:.0} total_ms={:.0} cont={:?}", std::env::var("CROC_CHUNK").unwrap_or("512".into()), u.prompt, u.prompt_ms, t0.elapsed().as_secs_f64() * 1e3, txt);
}
