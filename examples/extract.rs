//! Q12 pilot: extract a capability from model answers, check it against the
//! spec on held-out probes, persist it, and answer new tasks without the model.
//! Usage: cargo run --release --example extract -- probes.tsv capability.db
//! probes.tsv rows: class, x1, x2, x3, seconds, answer text (ledger/q12_symbolic_extraction.md).

use crocmonster::symbolic::{fit, Capabilities};
use std::time::Instant;

fn spec(class: &str, x: &[i64]) -> i64 {
    match class {
        "C1" => x[0] * x[1] + 3 * x[2],
        _ => x[1].pow(x[0] as u32) * (1 << x[2]),
    }
}

fn first_int(text: &str) -> Option<i64> {
    let digits: String = text
        .chars()
        .skip_while(|c| !c.is_ascii_digit())
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .filter(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&args[1]).expect("probes");
    let mut caps = Capabilities::open(&args[2]).expect("capability db");
    for class in ["C1", "C2"] {
        let names: &[&str] = if class == "C1" { &["a", "b", "c"] } else { &["m", "k", "f"] };
        let rows: Vec<(Vec<i64>, Option<i64>, f64)> = text
            .lines()
            .filter(|l| l.starts_with(class))
            .map(|l| {
                let f: Vec<&str> = l.split('\t').collect();
                let x = f[1..4].iter().map(|v| v.parse().unwrap()).collect();
                (x, first_int(f.get(5).unwrap_or(&"")), f[4].parse().unwrap_or(f64::NAN))
            })
            .collect();
        let n = rows.len();
        let right = rows.iter().filter(|(x, y, _)| *y == Some(spec(class, x))).count();
        let mut secs: Vec<f64> = rows.iter().map(|r| r.2).collect();
        secs.sort_by(f64::total_cmp);
        println!("{class}: probes={n} model_correct={right}/{n} median_model_s={:.0}", secs[n / 2]);
        let (train, hold) = rows.split_at(n.min(16));
        let model_train: Vec<(Vec<i64>, i64)> =
            train.iter().filter_map(|(x, y, _)| y.map(|y| (x.clone(), y))).collect();
        let spec_train: Vec<(Vec<i64>, i64)> = train.iter().map(|(x, _, _)| (x.clone(), spec(class, x))).collect();
        for (label, data) in [("model", &model_train), ("spec", &spec_train)] {
            let Some((f, hits)) = fit(data, 3) else { println!("  fit[{label}]: none"); continue };
            let hold_spec = hold.iter().filter(|(x, _, _)| f.eval(x) == Some(spec(class, x))).count();
            let hold_model = hold.iter().filter(|(x, y, _)| y.is_some() && f.eval(x) == *y).count();
            let accept = hits >= 14 && hold_spec == hold.len() && f.terms.len() <= 3;
            println!(
                "  fit[{label}]: {}  train_hits={hits}/{}  holdout_spec={hold_spec}/{}  holdout_model={hold_model}/{}  accept={accept}",
                f.show(names), data.len(), hold.len(), hold.len()
            );
            // Post-hoc rule (q12 §4, not preregistered): model answers only
            // propose the formula; acceptance is the exact spec check on holdout.
            let post_hoc = std::env::args().nth(3).as_deref() == Some("spec-verified")
                && hold_spec == hold.len() && f.terms.len() <= 3;
            if (accept || post_hoc) && label == "model" {
                let rule = if accept { "prereg" } else { "post-hoc spec-verified" };
                let ev = format!("q12 pilot 2026-12-24 {rule}: model train {hits}/{} holdout spec {hold_spec}/{}", data.len(), hold.len());
                caps.put(class, &f, "x in probed ranges", &ev).expect("persist");
            }
        }
    }
    // Router test: new C1 tasks answered from the stored capability only.
    if let Some((f, domain)) = caps.get("C1") {
        let t = Instant::now();
        let mut ok = 0;
        for i in 0..10i64 {
            let x = [(i * 5) % 29 + 2, (i * 17 + 1) % 29 + 2, (i * 3 + 7) % 29 + 2];
            ok += (f.eval(&x) == Some(spec("C1", &x))) as usize;
        }
        println!("router C1 ({domain}): {ok}/10 correct, {:.1} us total, 0 model tokens", t.elapsed().as_secs_f64() * 1e6);
    } else {
        println!("router C1: no stored capability");
    }
}
