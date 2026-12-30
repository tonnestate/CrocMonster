//! detok model.gguf ids.txt -> decoded text per line (QA_DUMP files, E1-26)
#[path = "../runtime/src/tok.rs"] mod tok;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t = tok::Tok::load(&a[1]);
    for l in std::fs::read_to_string(&a[2]).unwrap().lines() {
        let ids: Vec<u32> = l.split(',').filter_map(|s| s.trim().parse().ok()).collect();
        println!("{}\n=====", String::from_utf8_lossy(&t.decode(&ids)));
    }
}
