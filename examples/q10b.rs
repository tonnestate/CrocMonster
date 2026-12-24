//! Q10-2: multistage tasks in families (same wording, new numbers).
//!   q10b gen > tasks.tsv                      id family arm prompt gold
//!   q10b gen3 > tasks.tsv                     Q10-3: confusable wording (families 6-11)
//!   q10b score tasks.tsv answers.tsv capdir   (answers: id arm seconds text)
//! Arms: A1 direct; F1/F2 two independent CrocFormal formalizations (different
//! instructions and examples). `score` also replays the reuse policy:
//! formalize twice per instance, accept a template once two checked
//! formalizations of the family agree, then answer later instances from the
//! RustedDuck capability without a model call.
use crocmonster::formal::{coverage, equivalent, instantiate, numbers, skeleton, template, Program};
use crocmonster::symbolic::Capabilities;
use std::collections::HashMap;

struct Rng(u64);
impl Rng {
    fn r(&mut self, lo: i64, hi: i64) -> i64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        lo + (self.0 % (hi - lo + 1) as u64) as i64
    }
}

const SYNTAX: &str = "Notation: eine Zeile pro Schritt, name = Ausdruck; Ausdrücke nur aus Zahlen, + - * / , Klammern und Namen früherer Zeilen; die letzte Zeile heißt answer = ... . Belegungen zählen: n = count[a,b,c]{one(a,b) or(a,!c) xor(b,c)=1} (one = genau eine wahr, or = mindestens eine, !x = nicht x, xor(..)=1 verschieden, =0 gleich). Rechne nicht selbst, schreibe nur das Programm.";
const EX1: &str = "Beispiel: \"Ein Heft kostet 3 Euro, ein Stift 2 Euro. Tom kauft 4 Hefte und 5 Stifte.\" -> hefte = 4*3; stifte = 5*2; answer = hefte + stifte";
const EX2: &str = "Lege zuerst jede gegebene Größe als eigenen Namen an, dann die Rechenschritte. Beispiel: \"Ein Zug fährt 2 Stunden mit 60 km/h und danach 3 Stunden mit 40 km/h.\" -> t1 = 2; v1 = 60; t2 = 3; v2 = 40; s1 = t1*v1; s2 = t2*v2; answer = s1 + s2";

fn distinct(v: &[i64]) -> bool {
    let mut s = v.to_vec();
    s.sort();
    s.dedup();
    s.len() == v.len() && !v.contains(&100)
}

/// (prompt, gold) of family f, or None if the numbers collide.
fn task(f: usize, r: &mut Rng) -> Option<(String, i64)> {
    match f {
        0 => {
            let (p, a, b, c) = (r.r(3, 30) * 20, r.r(1, 5) * 10, r.r(1, 4) * 10, r.r(3, 12));
            distinct(&[p, a, b, c]).then(|| (format!("Ein Mantel kostet {p} Euro. Im Schlussverkauf wird der Preis um {a} Prozent gesenkt. An der Kasse gibt es auf den gesenkten Preis noch einmal {b} Prozent Rabatt. Für den Versand kommen {c} Euro hinzu. Wie viele Cent zahlt man insgesamt?"),
                p * (100 - a) * (100 - b) / 100 + c * 100))
        }
        1 => {
            let (a, b, t, k) = (r.r(3, 12), r.r(13, 25), r.r(4, 15), r.r(5, 30));
            let v = a * t + (a + b) * k;
            distinct(&[v, a, b, t]).then(|| (format!("Ein Becken fasst {v} Liter. Pumpe A fördert {a} Liter pro Minute, Pumpe B {b} Liter pro Minute. Zuerst läuft nur Pumpe A für {t} Minuten, danach laufen beide Pumpen zusammen, bis das Becken voll ist. Wie viele Minuten dauert das Füllen insgesamt?"), t + k))
        }
        2 => {
            let (e, m, z, d) = (r.r(2, 9) * 10, r.r(3, 11), r.r(2, 8), r.r(5, 60));
            let k = r.r(6, 20) * 100 - e * m;
            (k > 0 && distinct(&[k, e, m, z, d])).then(|| (format!("Auf einem Konto liegen {k} Euro. Jeden Monat werden {e} Euro eingezahlt. Nach {m} Monaten wird der gesamte Betrag einmalig mit {z} Prozent verzinst. Danach werden {d} Euro abgehoben. Wie viele Euro sind dann auf dem Konto?"),
                (k + e * m) * (100 + z) / 100 - d))
        }
        3 => {
            // conditions fixed for the family: or(b,d), one(c,d,a), one(c,e,a) -> 4 assignments
            let (p, q, g) = (r.r(2, 9), r.r(11, 40), r.r(41, 90));
            distinct(&[p, q, g]).then(|| (format!("Die Schalter a, b, c, d, e sind jeweils an oder aus. Bedingungen: b oder d ist an; genau einer von c, d, a ist an; genau einer von c, e, a ist an. Jede zulässige Schalterstellung wird {p}-mal getestet, jeder Test kostet {q} Euro, dazu kommt eine Grundgebühr von {g} Euro. Wie viele Euro kosten alle Tests zusammen?"), 4 * p * q + g))
        }
        4 => {
            let (n, m, x, y, w) = (r.r(12, 60), r.r(25, 55), r.r(61, 80), r.r(18, 24), r.r(81, 95));
            distinct(&[n, m, x, y, w]).then(|| (format!("Die {n} Mitglieder eines Vereins sind im Durchschnitt {m} Jahre alt. Ein {x} Jahre altes Mitglied tritt aus, zwei neue Mitglieder mit {y} und {w} Jahren treten ein. Wie groß ist danach die Summe aller Lebensalter in Jahren?"), n * m - x + y + w))
        }
        // Q10-3: confusable wording; each family has one plausible misreading that is still a
        // well-formed program (named in the comment)
        6 => {
            // trap: two discounts on the ORIGINAL price are additive, not multiplicative
            let (p, a, b, c) = (r.r(3, 30) * 20, r.r(1, 4) * 10, r.r(1, 3) * 5, r.r(3, 12));
            distinct(&[p, a, b, c]).then(|| (format!("Ein Mantel kostet {p} Euro. Es gibt {a} Prozent Saisonrabatt und zusätzlich {b} Prozent Treuerabatt; beide Rabatte werden auf den ursprünglichen Preis berechnet und dann zusammen abgezogen. Für den Versand kommen {c} Euro hinzu. Wie viele Cent zahlt man insgesamt?"),
                p * (100 - a - b) + c * 100))
        }
        7 => {
            // trap: pump B drains, so the rates subtract
            let (a, b, t, k) = (r.r(14, 30), r.r(3, 12), r.r(4, 15), r.r(5, 30));
            let v = a * t + (a - b) * k;
            distinct(&[v, a, b, t]).then(|| (format!("Ein Becken fasst {v} Liter. Pumpe A füllt {a} Liter pro Minute ein, Pumpe B pumpt {b} Liter pro Minute ab. Zuerst läuft nur Pumpe A für {t} Minuten, danach laufen beide Pumpen gleichzeitig, bis das Becken voll ist. Wie viele Minuten dauert das Füllen insgesamt?"), t + k))
        }
        8 => {
            // trap: the new average divides by n + 1 (one leaves, two join)
            let (n, x, y, w) = (r.r(12, 40), r.r(61, 80), r.r(18, 24), r.r(81, 95));
            let m = r.r(25, 55);
            let total = n * m - x + y + w;
            (total % (n + 1) == 0 && distinct(&[n, m, x, y, w])).then(|| (format!("Die {n} Mitglieder eines Vereins sind im Durchschnitt {m} Jahre alt. Ein {x} Jahre altes Mitglied tritt aus, zwei neue Mitglieder mit {y} und {w} Jahren treten ein. Wie hoch ist danach das Durchschnittsalter in Jahren?"), total / (n + 1)))
        }
        9 => {
            // trap: posts at both ends, L/d + 1 per side
            let (d, k, s, c) = (r.r(2, 5), r.r(6, 30), r.r(3, 9), r.r(11, 40));
            let l = d * k;
            distinct(&[l, d, s, c]).then(|| (format!("Entlang einer geraden Strecke von {l} Metern wird ein Zaun gebaut. Alle {d} Meter steht ein Pfosten, auch am Anfang und am Ende. Jeder Pfosten kostet {c} Euro, und für die Montage kommen pro Pfosten {s} Euro dazu. Wie viele Euro kosten die Pfosten mit Montage?"), (k + 1) * (c + s)))
        }
        10 => {
            // trap: the price rises by a% and then falls by b% of the RAISED price
            let (p, a, b, c) = (r.r(2, 20) * 100, r.r(1, 5) * 10, r.r(1, 4) * 10, r.r(2, 9));
            distinct(&[p, a, b, c]).then(|| (format!("Ein Fahrrad kostet {p} Euro. Der Preis steigt zuerst um {a} Prozent. Danach sinkt der neue Preis um {b} Prozent. Wie viele Cent kosten {c} Fahrräder dann zusammen?"), c * p * (100 + a) * (100 - b) / 100))
        }
        11 => {
            // trap: "in t years A will be twice as old as B is now" (B's age is today's)
            let (b, t, s) = (r.r(8, 30), r.r(2, 9), r.r(3, 12));
            let a = 2 * b - t;
            (a > b && distinct(&[b, t, s, a])).then(|| (format!("Bernd ist heute {b} Jahre alt. In {t} Jahren wird Anna doppelt so alt sein, wie Bernd heute ist. Wie alt ist Anna in {s} Jahren?"), a + s))
        }
        _ => {
            let (l, b, w, f) = (r.r(12, 40), r.r(15, 30), r.r(2, 4), r.r(5, 9));
            let area = l * (b - w);
            (area % f == 0 && distinct(&[l, b, w, f])).then(|| (format!("Ein rechteckiger Garten ist {l} m lang und {b} m breit. Ein {w} m breiter Weg führt entlang der gesamten Länge durch den Garten. Die übrige Fläche wird mit Rasen eingesät, ein Kilogramm Samen reicht für {f} Quadratmeter. Wie viele Kilogramm Samen braucht man?"), area / f))
        }
    }
}

fn gen(families: std::ops::Range<usize>, seed: u64) {
    let mut r = Rng(seed);
    for f in families {
        let mut k = 0;
        while k < 4 {
            let Some((p, g)) = task(f, &mut r) else { continue };
            let id = format!("f{f}i{k}");
            println!("{id}\t{f}\tA1\t{p} Antworte nur mit der Zahl.\t{g}");
            println!("{id}\t{f}\tF1\t{p} {SYNTAX} {EX1}\t{g}");
            println!("{id}\t{f}\tF2\t{p} {SYNTAX} {EX2}\t{g}");
            k += 1;
        }
    }
}

fn first_int(s: &str) -> Option<i64> {
    let t: String = s.replace(['.', '\u{a0}'], "");
    let b = t.as_bytes();
    let st = b.iter().position(|c| c.is_ascii_digit())?;
    t[st..].chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().ok()
}

struct Formalized {
    value: Option<i128>,
    covered: bool,
    tpl: Option<String>,
}

fn formalize(text: &str, answer: &str) -> Formalized {
    let p = Program::parse(&answer.replace(';', "\n"));
    let value = p.as_ref().and_then(|p| p.eval()).and_then(|(v, _)| v.integer());
    let covered = p.as_ref().is_some_and(|p| coverage(text, p).is_empty());
    let tpl = p.as_ref().and_then(|p| template(text, p));
    Formalized { value, covered, tpl }
}

fn score(tasks: &str, answers: &str, capdir: &str) {
    let mut task_of: HashMap<String, (usize, String, i64)> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    for l in std::fs::read_to_string(tasks).unwrap().lines() {
        let f: Vec<&str> = l.split('\t').collect();
        if f[2] == "A1" {
            let text = f[3].trim_end_matches(" Antworte nur mit der Zahl.").to_string();
            task_of.insert(f[0].into(), (f[1].parse().unwrap(), text, f[4].parse().unwrap()));
            order.push(f[0].into());
        }
    }
    let mut ans: HashMap<(String, String), (f64, String)> = HashMap::new();
    for l in std::fs::read_to_string(answers).unwrap().lines() {
        let f: Vec<&str> = l.splitn(4, '\t').collect();
        if f.len() == 4 {
            ans.insert((f[0].into(), f[1].into()), (f[2].replace(',', ".").parse().unwrap_or(f64::NAN), f[3].into()));
        }
    }
    let (mut c_a1, mut c_f1, mut c_f2, mut c_dual, mut n) = (0, 0, 0, 0, 0);
    let (mut wrong_flagged, mut wrong, mut right_flagged, mut right) = (0, 0, 0, 0);
    let (mut wf_wrong, mut wf_flagged, mut acc_wrong) = (0u32, 0u32, 0u32);
    let mut t_a1 = Vec::new();
    let mut t_f = Vec::new();
    println!("id\tgold\tA1\tF1\tF2\tcov1\tcov2\tsame_tpl");
    for id in &order {
        let (_, text, gold) = &task_of[id];
        let get = |arm: &str| ans.get(&(id.clone(), arm.to_string())).cloned().unwrap_or((f64::NAN, String::new()));
        let (s1, a1) = get("A1");
        let (sf1, f1t) = get("F1");
        let (sf2, f2t) = get("F2");
        let (x1, x2) = (formalize(text, &f1t), formalize(text, &f2t));
        let g = *gold as i128;
        let ok1 = x1.value == Some(g);
        n += 1;
        c_a1 += (first_int(&a1) == Some(*gold)) as u32;
        c_f1 += ok1 as u32;
        c_f2 += (x2.value == Some(g)) as u32;
        // Dual policy: answer only when both formalizations agree and F1 covers the text.
        let accept = x1.value.is_some() && x1.value == x2.value && x1.covered;
        c_dual += (accept && ok1) as u32;
        let flagged = !accept;
        if ok1 { right += 1; right_flagged += flagged as u32 } else { wrong += 1; wrong_flagged += flagged as u32 }
        // Q10-3: wrong but well-formed (parses, evaluates) F1, and accepted-but-wrong
        if x1.value.is_some() && !ok1 { wf_wrong += 1; wf_flagged += flagged as u32 }
        acc_wrong += (accept && !ok1) as u32;
        t_a1.push(s1);
        t_f.push(sf1 + sf2);
        println!("{id}\t{gold}\t{:?}\t{:?}\t{:?}\t{}\t{}\t{}", first_int(&a1), x1.value, x2.value, x1.covered, x2.covered,
                 matches!((&x1.tpl, &x2.tpl), (Some(a), Some(b)) if equivalent(a, b, numbers(text).len(), 8)));
    }
    let med = |v: &mut Vec<f64>| { v.sort_by(|a, b| a.total_cmp(b)); v[v.len() / 2] };
    println!("# A1 {c_a1}/{n} (median {:.0} s) | F1 {c_f1}/{n} | F2 {c_f2}/{n} | dual-accepted and correct {c_dual}/{n} (median F1+F2 {:.0} s)", med(&mut t_a1), med(&mut t_f));
    println!("# equivalence checks on F1: wrong {wrong}, flagged {wrong_flagged}; right {right}, flagged {right_flagged}");
    println!("# well-formed wrong F1 {wf_wrong}, flagged {wf_flagged}; accepted-but-wrong {acc_wrong}");

    // Reuse replay: instances in family order; a template is accepted when two
    // checked formalizations (F1/F2 of the instances seen so far) agree.
    let _ = std::fs::remove_dir_all(capdir);
    let _ = std::fs::remove_file(capdir);
    let mut cap = Capabilities::open(capdir).unwrap();
    let (mut calls, mut correct, mut from_cap, mut cap_wrong) = (0u32, 0u32, 0u32, 0u32);
    let mut seen: HashMap<String, Vec<String>> = HashMap::new();
    for id in &order {
        let (fam, text, gold) = &task_of[id];
        let sk = skeleton(text);
        if let Some((tpl, _)) = cap.get_text(&sk) {
            let v = instantiate(&tpl, text).and_then(|p| p.eval()).and_then(|(v, _)| v.integer());
            from_cap += 1;
            let ok = v == Some(*gold as i128);
            correct += ok as u32;
            cap_wrong += (!ok) as u32;
            println!("reuse\t{id}\tfamily {fam}\tcapability\t{v:?}\t{}", if ok { "OK" } else { "FAIL" });
            continue;
        }
        calls += 2;
        let get = |arm: &str| ans.get(&(id.clone(), arm.to_string())).map(|a| a.1.clone()).unwrap_or_default();
        let (x1, x2) = (formalize(text, &get("F1")), formalize(text, &get("F2")));
        let accept = x1.value.is_some() && x1.value == x2.value && x1.covered;
        let ok = accept && x1.value == Some(*gold as i128);
        correct += ok as u32;
        let pool = seen.entry(sk.clone()).or_default();
        let slots = numbers(text).len();
        'acc: for x in [&x1, &x2] {
            if let (Some(t), true) = (&x.tpl, x.covered && x.value.is_some()) {
                for old in pool.iter() {
                    if equivalent(old, t, slots, 8) {
                        cap.put_text(&sk, t, "crocformal", "two checked formalizations agree on 8 random points").unwrap();
                        break 'acc;
                    }
                }
                pool.push(t.clone());
            }
        }
        println!("reuse\t{id}\tfamily {fam}\tmodel x2\t{:?}\t{}", x1.value, if ok { "OK" } else if accept { "FAIL" } else { "ABSTAIN" });
    }
    println!("# reuse replay: {correct}/{} correct, model calls {calls} (all-model policy: {}), from capability {from_cap}, capability errors {cap_wrong}",
             order.len(), 2 * order.len());
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("gen") => gen(0..6, 0x2545f4914f6cdd1d),
        Some("gen3") => gen(6..12, 0x9e3779b97f4a7c15),
        Some("score") => score(&a[2], &a[3], &a[4]),
        _ => eprintln!("usage: q10b gen | q10b score tasks.tsv answers.tsv capdir"),
    }
}
