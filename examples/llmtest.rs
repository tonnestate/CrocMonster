//! Smoke check of tools/llm.rs (TC-006): tokenizer, generation, grammar, state reuse.
#[path = "../tools/llm.rs"] mod llm;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut m = llm::Llm::load(&a[1], &a[2], 4096, 4, 256).unwrap();
    let sys = m.encode("<|im_start|>system\nDu rechnest nicht selbst, du schreibst nur ein Programm.<|im_end|>\n");
    let t = std::time::Instant::now(); m.keep(&sys).unwrap(); println!("block {} tok kept in {:?}, state {} bytes", sys.len(), t.elapsed(), m.snaps[0].1.len());
    let mut p = sys.clone(); p.extend(m.encode("<|im_start|>user\nWie viele Primzahlen liegen zwischen 10 und 30?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    let g = r#"root ::= line (";" " "? line)* | line ("\n" line)*
line ::= name " "? "=" " "? expr
name ::= [a-z_] [a-z0-9_]*
expr ::= [-a-z0-9_ +*/^().,\[\]{}!=<>&|]+"#;
    for gr in [None, Some(g)] {
        let t = std::time::Instant::now();
        let (txt, u) = m.generate(&p, 96, gr, &mut |s| s.contains("answer") && s.ends_with('\n')).unwrap();
        println!("grammar={} {:?} {:?}\n{txt}\n---", gr.is_some(), u, t.elapsed());
    }
}
