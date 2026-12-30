//! tools/tok.rs against llama-server /tokenize (with special tokens) on a fixed text set; prints mismatches.
//!   toktest model.gguf port
#[path = "../runtime/src/tok.rs"] mod tok;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t = tok::Tok::load(&a[1]);
    let texts = ["The capital of France is", "Grüße aus München! Straße 12345, 3.14159 und 1e-7.", "  leading spaces\n\n\ttabs\r\n  trailing   ",
        "I'm sure they'll say it's what we've DONE, isn't it? He'D", "fn main() { println!(\"{}\", x[0] + 2); } // ok", "日本語のテキストと한국어 그리고 العربية",
        "emoji 😀👍🏽 and symbols ©®™ — –", "<|im_start|>user\nHallo<|im_end|>\n<|im_start|>assistant\n", "a\n\n\nb   \n c", "ÀÉÎõü ñ ç ß ẞ", "x²³ ½ ①②"];
    let mut bad = 0;
    for s in texts {
        let ours = t.encode(s);
        let body = serde_json::json!({"content": s, "add_special": false, "parse_special": true}).to_string();
        let r = std::process::Command::new("curl").args(["-s", "-m", "20", &format!("127.0.0.1:{}/tokenize", a[2]), "-d", &body]).output().unwrap();
        let v: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
        let theirs: Vec<u32> = v["tokens"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let rt = t.decode(&ours) == s.as_bytes();
        if ours != theirs || !rt { bad += 1; println!("MISMATCH {s:?}\n ours   {ours:?}\n theirs {theirs:?} roundtrip {rt}"); }
    }
    println!("{} / {} equal", texts.len() - bad, texts.len());
}
