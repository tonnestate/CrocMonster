//! E1-18: pool overhead per par() call: poolbench [iters=20000] [work=0]
#[path = "../runtime/src/engine.rs"] #[allow(dead_code)] mod engine;
#[path = "../runtime/src/tok.rs"] #[allow(dead_code)] mod tok;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let it = a.get(1).and_then(|v| v.parse().ok()).unwrap_or(20000); let w = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(0);
    println!("par overhead {:.2} us (iters {it}, work {w})", engine::par_overhead(it, w) * 1e6);
}
