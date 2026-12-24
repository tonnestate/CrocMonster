//! Prints the startup plan for a model file: `cargo run --release --example startup -- <model.gguf> [threshold]`.
//! Output `populate=<0|1> prefetch=<0|1> resident=<share>`; a launcher sets CROC_NO_POPULATE and starts
//! `crocmonster::startup::prefetch` accordingly (Q8).
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let p = std::path::Path::new(&a[1]);
    let th: f64 = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(0.5);
    let t = std::time::Instant::now();
    let r = crocmonster::startup::resident_fraction(p).ok().flatten();
    let plan = crocmonster::startup::plan(p, th);
    println!("populate={} prefetch={} resident={:?} decide_ms={:.2}", plan.populate as u8, plan.prefetch as u8, r, t.elapsed().as_secs_f64() * 1e3);
}
