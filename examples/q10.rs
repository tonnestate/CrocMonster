//! Q10-1: task set with exact verifiers, and scoring of model answers.
//!   q10 gen  > tasks.tsv            id class arm prompt gold
//!   q10 score tasks.tsv answers.tsv  (answers: id arm seconds text)
//! Arms: A1 = model answers directly; A4 = model writes a formula (arithmetic
//! expression or constraint lines) and the exact kernel computes the answer.
use crocmonster::calc;
use crocmonster::constraint::{Constraint, Instance};
use std::collections::HashMap;

struct Rng(u64);
impl Rng {
    fn next(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

const NAMES: &[u8] = b"abcde";
const FORMAL_ARITH: &str = " Rechne nicht selbst. Antworte nur mit einem einzigen arithmetischen Ausdruck aus Zahlen, + - * / und Klammern, der das Ergebnis berechnet.";
const FORMAL_LOGIC: &str = " Rechne nicht selbst. Übersetze nur die Bedingungen, eine pro Zeile, in diese Notation und schreibe sonst nichts: one(x,y,z) heißt genau eine ist wahr; or(x,!y) heißt x oder nicht y; xor(x,y)=1 heißt verschieden; xor(x,y)=0 heißt gleich.";

fn arith(i: u64, r: &mut Rng) -> (String, i128) {
    let (a, b, c, d) = (r.next(40) as i128 + 3, r.next(12) as i128 + 2, r.next(30) as i128 + 5, r.next(9) as i128 + 2);
    match i % 5 {
        0 => (format!("Ein Zug fährt {b} Stunden mit {a} km/h und danach {d} Stunden mit {c} km/h. Wie viele Kilometer legt er insgesamt zurück?"), a * b + c * d),
        1 => (format!("Lisa kauft {b} Hefte zu je {a} Cent und {d} Stifte zu je {c} Cent. Sie bezahlt mit einem 20-Euro-Schein. Wie viele Cent Wechselgeld bekommt sie?"), 2000 - a * b - c * d),
        2 => (format!("In einem Lager liegen {} Kisten. Jeden Tag werden {b} Kisten abgeholt und {d} neue geliefert. Wie viele Kisten liegen nach {} Tagen im Lager?", a * 10, d + 1), a * 10 - (b - d) * (d + 1)),
        3 => (format!("Ein Rechteck ist {a} cm lang und {b} cm breit. Aus ihm wird ein Quadrat mit {d} cm Seitenlänge ausgeschnitten. Wie groß ist die Restfläche in Quadratzentimetern?"), a * b - d * d),
        _ => (format!("{d} Freunde teilen sich eine Rechnung von {} Euro gleichmäßig, danach zahlt jeder noch {b} Euro Trinkgeld. Wie viele Euro zahlt jeder insgesamt?", a * d), a + b),
    }
}

fn logic(r: &mut Rng) -> (String, Instance) {
    let mut cs = Vec::new();
    let mut text = Vec::new();
    let pick = |r: &mut Rng, k: usize| {
        let mut v: Vec<u32> = Vec::new();
        while v.len() < k {
            let x = r.next(5) as u32;
            if !v.contains(&x) {
                v.push(x);
            }
        }
        v
    };
    let n = |v: u32| NAMES[v as usize] as char;
    for _ in 0..3 + r.next(2) {
        match r.next(3) {
            0 => {
                let v = pick(r, 3);
                text.push(format!("genau eine von {}, {}, {} ist wahr", n(v[0]), n(v[1]), n(v[2])));
                cs.push(Constraint::ExactOne(v));
            }
            1 => {
                let v = pick(r, 2);
                let p = r.next(2) == 1;
                text.push(format!("{} und {} sind {}", n(v[0]), n(v[1]), if p { "verschieden" } else { "gleich" }));
                cs.push(Constraint::Xor(v, p));
            }
            _ => {
                let v = pick(r, 2);
                let s = r.next(2) == 1;
                text.push(format!("{} oder {}{}", n(v[0]), if s { "" } else { "nicht " }, n(v[1])));
                cs.push(Constraint::Clause(vec![(v[0], true), (v[1], s)]));
            }
        }
    }
    (format!("Die Variablen a, b, c, d, e sind jeweils wahr oder falsch. Bedingungen: {}. Wie viele Belegungen aller fünf Variablen erfüllen alle Bedingungen?", text.join("; ")),
     Instance { vars: 5, constraints: cs })
}

const PEOPLE: &[(&str, &str, u32, &str)] = &[
    ("Jonas Weber", "Leipzig", 34, "Elektriker"), ("Mira Hoffmann", "Kiel", 27, "Ärztin"),
    ("Paul Schreiber", "Ulm", 51, "Bäcker"), ("Lena Brandt", "Trier", 42, "Lehrerin"),
    ("Tom Fischer", "Bremen", 19, "Student"), ("Sara Keller", "Erfurt", 63, "Architektin"),
    ("Erik Vogel", "Passau", 38, "Koch"), ("Nina Roth", "Göttingen", 45, "Juristin"),
    ("Felix Lang", "Rostock", 29, "Pilot"), ("Anna Busch", "Mainz", 56, "Gärtnerin"),
];
const FACTS: &[(&str, &str)] = &[
    ("Wie heißt die Hauptstadt von Australien?", "canberra"),
    ("Welches chemische Element hat das Symbol Fe?", "eisen"),
    ("In welchem Jahr fiel die Berliner Mauer?", "1989"),
    ("Wer schrieb den Roman 'Die Blechtrommel'?", "grass"),
    ("Welcher Planet ist der Sonne am nächsten?", "merkur"),
    ("Wie viele Bundesländer hat Deutschland?", "16"),
    ("Welcher Fluss fließt durch Wien?", "donau"),
    ("Wie heißt der höchste Berg Deutschlands?", "zugspitze"),
    ("Wer komponierte die Oper 'Die Zauberflöte'?", "mozart"),
    ("Was ist die chemische Formel von Wasser?", "h2o"),
];

fn gen() {
    let mut r = Rng(0x9e3779b97f4a7c15);
    let only = " Antworte nur mit der Zahl.";
    for i in 0..10 {
        let (p, g) = arith(i, &mut r);
        println!("ar{i}\tarith\tA1\t{p}{only}\t{g}");
        println!("ar{i}\tarith\tA4\t{p}{FORMAL_ARITH}\t{g}");
    }
    for i in 0..10 {
        let (p, inst) = logic(&mut r);
        let g = inst.count().expect("count");
        println!("lo{i}\tlogic\tA1\t{p}{only}\t{g}");
        println!("lo{i}\tlogic\tA4\t{p}{FORMAL_LOGIC}\t{g}");
    }
    for (i, (name, city, age, job)) in PEOPLE.iter().enumerate() {
        println!("js{i}\tjson\tA1\tExtrahiere aus dem Text Name, Wohnort und Alter. Text: \"Seit Jahren arbeitet {name} als {job}. Mit {age} Jahren lebt {} heute in {city}.\" Antworte nur mit JSON der Form {{\"name\": ..., \"ort\": ..., \"alter\": ...}}.\t{name}|{city}|{age}",
                 if job.ends_with('n') { "sie" } else { "er" });
    }
    for (i, (q, k)) in FACTS.iter().enumerate() {
        println!("fa{i}\tfact\tA1\t{q} Antworte kurz.\t{k}");
    }
}

fn first_int(s: &str) -> Option<i128> {
    let b = s.as_bytes();
    let st = b.iter().position(|c| c.is_ascii_digit())?;
    let neg = st > 0 && b[st - 1] == b'-';
    let v: i128 = s[st..].chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().ok()?;
    Some(if neg { -v } else { v })
}

/// The expression: the longest run of formula characters in the answer.
fn formula(s: &str) -> Option<i128> {
    let s = s.replace('×', "*").replace('·', "*").replace(':', "/").replace('−', "-");
    let ok = |c: char| c.is_ascii_digit() || " +-*/().,".contains(c);
    let best = s.split(|c: char| !ok(c)).map(str::trim).filter(|t| t.chars().any(|c| c.is_ascii_digit())).max_by_key(|t| t.len())?;
    calc::evaluate(best)?.integer()
}

/// Constraint lines in the notation of FORMAL_LOGIC; any unparsable piece fails.
fn constraints(s: &str) -> Option<u128> {
    let var = |t: &str| NAMES.iter().position(|&c| t.trim() == (c as char).to_string()).map(|p| p as u32);
    let mut cs = Vec::new();
    // One answer line (newlines were turned into blanks): constraints follow
    // each other, separated by blanks, `;` or `,`; nothing else is allowed.
    let s: String = s.chars().filter(|c| !c.is_whitespace() && *c != '`').collect();
    let mut rest = s.as_str();
    loop {
        rest = rest.trim_start_matches([';', ',', '.']);
        if rest.is_empty() {
            break;
        }
        let (head, r) = rest.split_once('(')?;
        let (args, r) = r.split_once(')')?;
        let (parity, r) = match r.as_bytes() {
            [b'=', b'1', ..] => (Some(true), &r[2..]),
            [b'=', b'0', ..] => (Some(false), &r[2..]),
            _ => (None, r),
        };
        rest = r;
        let args: Vec<&str> = args.split(',').collect();
        cs.push(match (head, parity) {
            ("one", None) => Constraint::ExactOne(args.iter().map(|a| var(a)).collect::<Option<_>>()?),
            ("or", None) => Constraint::Clause(args.iter().map(|a| match a.strip_prefix('!') {
                Some(x) => var(x).map(|v| (v, false)),
                None => var(a).map(|v| (v, true)),
            }).collect::<Option<_>>()?),
            ("xor", Some(p)) => Constraint::Xor(args.iter().map(|a| var(a)).collect::<Option<_>>()?, p),
            _ => return None,
        });
    }
    if cs.is_empty() {
        return None;
    }
    Instance { vars: 5, constraints: cs }.count().ok()
}

fn json_ok(s: &str, gold: &str) -> bool {
    let g: Vec<&str> = gold.split('|').collect();
    let field = |k: &str| -> Option<String> {
        let i = s.find(&format!("\"{k}\""))? + k.len() + 2;
        let v = s[i..].trim_start().strip_prefix(':')?.trim_start();
        Some(v.trim_start_matches('"').chars().take_while(|&c| c != '"' && c != ',' && c != '}').collect::<String>().trim().to_string())
    };
    s.contains('{') && field("name").as_deref() == Some(g[0]) && field("ort").as_deref() == Some(g[1]) && field("alter").as_deref() == Some(g[2])
}

fn score(tasks: &str, answers: &str) {
    let mut t: HashMap<(String, String), (String, String)> = HashMap::new();
    for l in std::fs::read_to_string(tasks).unwrap().lines() {
        let f: Vec<&str> = l.split('\t').collect();
        t.insert((f[0].into(), f[2].into()), (f[1].into(), f[4].into()));
    }
    let mut agg: HashMap<(String, String), (u32, u32, Vec<f64>)> = HashMap::new();
    for l in std::fs::read_to_string(answers).unwrap().lines() {
        let f: Vec<&str> = l.splitn(4, '\t').collect();
        if f.len() < 4 {
            continue;
        }
        let Some((class, gold)) = t.get(&(f[0].into(), f[1].into())) else { continue };
        let txt = f[3];
        let ok = match (class.as_str(), f[1]) {
            ("arith", "A1") | ("logic", "A1") => first_int(txt).map(|v| v.to_string()) == Some(gold.clone()),
            ("arith", _) => formula(txt).map(|v| v.to_string()) == Some(gold.clone()),
            ("logic", _) => constraints(txt).map(|v| v.to_string()) == Some(gold.clone()),
            ("json", _) => json_ok(txt, gold),
            _ => txt.to_lowercase().contains(gold.as_str()),
        };
        println!("{}\t{}\t{}\t{}", f[0], f[1], if ok { "OK" } else { "FAIL" }, f[2]);
        let e = agg.entry((class.clone(), f[1].into())).or_default();
        e.0 += ok as u32;
        e.1 += 1;
        e.2.push(f[2].replace(',', ".").parse().unwrap_or(f64::NAN));
    }
    let mut keys: Vec<_> = agg.keys().cloned().collect();
    keys.sort();
    for k in keys {
        let (ok, n, mut s) = agg[&k].clone();
        s.sort_by(|a, b| a.total_cmp(b));
        let total: f64 = s.iter().sum();
        println!("# {} {}: {ok}/{n} correct, median {:.0} s, total {:.0} s, M1 {:.4} correct per s", k.0, k.1, s[s.len() / 2], total, ok as f64 / total);
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("gen") => gen(),
        Some("score") => score(&a[2], &a[3]),
        _ => eprintln!("usage: q10 gen | q10 score tasks.tsv answers.tsv"),
    }
}
