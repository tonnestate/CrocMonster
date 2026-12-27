//! E1-21: prompt-lookup (n-gram) drafting simulated on greedy outputs: lookup_sim dump.txt
//! Each line = generated token ids of one item. Per step: draft up to K tokens that followed the most recent earlier occurrence of the
//! last n tokens (n = 3, then 2); accept the matching prefix; the step always yields one model token more. Prints tokens/step per K.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let seqs: Vec<Vec<u32>> = std::fs::read_to_string(&a[1]).unwrap().lines().filter(|l| !l.is_empty())
        .map(|l| l.split(',').map(|x| x.parse().unwrap()).collect()).collect();
    for k in 1..=6 {
        let (mut toks, mut steps, mut drafted) = (0usize, 0usize, 0usize);
        for s in &seqs {
            let mut i = 0;
            while i < s.len() {
                let mut d: &[u32] = &[];
                for n in [3usize, 2] { if i >= n { let key = &s[i - n..i];
                    if let Some(p) = (0..i - n).rev().find(|&p| &s[p..p + n] == key) { d = &s[p + n..(p + n + k).min(i)]; break; } } }
                let acc = d.iter().zip(&s[i..]).take_while(|(x, y)| x == y).count();
                drafted += d.len(); i += acc + 1; toks += acc + 1; steps += 1;
            }
        }
        println!("K={k} tokens/step {:.3} (items {}, tokens {toks}, steps {steps}, mean draft len {:.2})", toks as f64 / steps as f64, seqs.len(), drafted as f64 / steps as f64);
    }
}
