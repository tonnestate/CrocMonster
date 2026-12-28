//! Answer path: stored capability first, model only for unseen task structures.
//!
//! 1. The task text's skeleton (numbers replaced by `#`) is looked up in the capability store;
//!    a stored template is instantiated with the text's numbers and evaluated exactly (no model).
//! 2. Otherwise the model writes two independent formalizations (F1, F2). The value is accepted
//!    when both evaluate to the same value and F1 uses every number of the text.
//! 3. A template is stored once two checked formalizations of the same skeleton are the same
//!    computation (randomised identity test, `formal::equivalent`); later texts with that
//!    skeleton are answered by step 1.
//!    Disagreement: abstain (no unchecked value is returned).

use crate::calc::Q;
use crate::formal::{coverage, equivalent, instantiate, numbers, skeleton, template, Program};
use crate::symbolic::Capabilities;
use std::collections::HashMap;

pub const SYNTAX: &str = "Notation: eine Zeile pro Schritt, name = Ausdruck; Ausdrücke nur aus Zahlen, + - * / , Klammern und Namen früherer Zeilen; die letzte Zeile heißt answer = ... . Belegungen zählen: n = count[a,b,c]{one(a,b) or(a,!c) xor(b,c)=1} (one = genau eine wahr, or = mindestens eine, !x = nicht x, xor(..)=1 verschieden, =0 gleich). Rechne nicht selbst, schreibe nur das Programm.";
pub const EX1: &str = "Beispiel: \"Ein Heft kostet 3 Euro, ein Stift 2 Euro. Tom kauft 4 Hefte und 5 Stifte.\" -> hefte = 4*3; stifte = 5*2; answer = hefte + stifte";
pub const EX2: &str = "Lege zuerst jede gegebene Größe als eigenen Namen an, dann die Rechenschritte. Beispiel: \"Ein Zug fährt 2 Stunden mit 60 km/h und danach 3 Stunden mit 40 km/h.\" -> t1 = 2; v1 = 60; t2 = 3; v2 = 40; s1 = t1*v1; s2 = t2*v2; answer = s1 + s2";

/// Q13-13 experiment switch CROC_SHORT=1: ask for short names (fewer decode tokens; names carry no meaning for the verifier).
pub const SHORT: &str = "Verwende kurze Namen mit höchstens drei Zeichen (z. B. a, b, p1). ";
fn short() -> &'static str {
    if std::env::var("CROC_SHORT").as_deref() == Ok("1") { SHORT } else { "" }
}
pub fn prompt_f1(text: &str) -> String {
    format!("{text} {SYNTAX} {}{EX1}", short())
}
pub fn prompt_f2(text: &str) -> String {
    format!("{text} {SYNTAX} {}{EX2}", short())
}
pub const EX3: &str = "Ordne jeder Zahl im Text zuerst ihre Bedeutung zu (Menge, Preis, Dauer, Anteil); Zahlen, die für die Frage keine Rolle spielen, lässt du weg. Ist die gesuchte Größe nur über eine Beziehung bestimmt, schreibe name = solve(linke Seite == rechte Seite), wobei name in der Gleichung vorkommt. Beispiel: \"Von 100 Euro werden 4 gleich teure Einkäufe bezahlt und 15 Euro Trinkgeld gegeben; die Geldbörse ist 3 Jahre alt. Danach sind noch 25 Euro übrig. Was kostet ein Einkauf?\" -> start = 100; anzahl = 4; trinkgeld = 15; rest = 25; einkauf = solve(start - anzahl*einkauf - trinkgeld == rest); answer = einkauf";
/// Tie-break (Q13-5): asked only when F1/F2 are not accepted.
pub fn prompt_f3(text: &str) -> String {
    format!("{text} {SYNTAX} {EX3}")
}

#[derive(Clone, Debug, PartialEq)]
pub enum Source {
    Capability,
    Model { calls: u32 },
    Abstain { calls: u32 },
}

pub struct Formalized {
    pub value: Option<Q>,
    pub covered: bool,
    /// text numbers no live statement uses; None if the answer does not parse
    pub unused: Option<Vec<Q>>,
    pub tpl: Option<String>,
    /// unit consistency (Q13-11); gates the opt-in tie-break
    pub units: crate::units::Verdict,
}

/// Dual acceptance: equal values, and F1 either uses every text number or both
/// formalizations independently leave exactly the same numbers unused (distractors).
pub fn accepts(x1: &Formalized, x2: &Formalized) -> bool {
    x1.value.is_some() && x1.value == x2.value && (x1.covered || (x1.unused.is_some() && x1.unused == x2.unused))
}

/// Parse and evaluate one model answer (`;` or newlines separate statements).
pub fn formalize(text: &str, answer: &str) -> Formalized {
    // German transliteration: the model writes füllmenge and fuellmenge for the same binding (Q10-5 f20i2)
    let mut a = answer.replace(';', "\n");
    for (u, t) in [("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("Ä", "Ae"), ("Ö", "Oe"), ("Ü", "Ue"), ("ß", "ss")] {
        a = a.replace(u, t);
    }
    let p = Program::parse(&a);
    let value = p.as_ref().and_then(|p| p.eval()).map(|(v, _)| v);
    let unused = p.as_ref().map(|p| coverage(text, p));
    let covered = unused.as_ref().is_some_and(|u| u.is_empty());
    let tpl = p.as_ref().and_then(|p| template(text, p));
    let units = p.as_ref().map_or(crate::units::Verdict::Unknown, |p| crate::units::check(text, p));
    Formalized { value, covered, unused, tpl, units }
}

pub struct Solver {
    pub cap: Capabilities,
    // checked candidate templates per skeleton with the text numbers they came from, not yet confirmed by a second one
    pool: HashMap<String, Vec<(String, Vec<Q>)>>,
    /// Q13-5 tie-break (third formalization on disagreement). Off by default since Q13-8: F2 and F3 shared a
    /// unit error (h x m/s) and outvoted a correct F1. Opt-in: CROC_F3=1; since Q13-11 both members of the
    /// agreeing pair must be unit-consistent (units::check). Tie-broken values never become templates.
    pub tiebreak: bool,
}

/// Slots (text numbers) a template never reads. A template generalizes over a slot only if it reads it or two
/// confirming instances showed different values there (then the slot is a distractor); otherwise the slot is
/// structural for this template (Q13-1: a loop unrolled for n = 2 years ignores n) and is stored as a guard.
fn unread(tpl: &str, slots: usize) -> Vec<usize> {
    (0..slots).filter(|j| {
        let key = format!("${j}");
        !tpl.match_indices(&key).any(|(i, _)| !tpl[i + key.len()..].starts_with(|c: char| c.is_ascii_digit()))
    }).collect()
}

/// Unconfirmed candidate templates of a skeleton, persisted in the store under the class text `skeleton#cand`
/// (records separated by U+1E, fields by U+1F: text numbers as num/den, template), so a later process can confirm
/// them (Q13-3: one croc CLI process per task lost every candidate). Keeps the newest 8 per skeleton.
fn load_pool(cap: &mut Capabilities, sk: &str) -> Vec<(String, Vec<Q>)> {
    let Some((p, _)) = cap.get_text(&format!("{sk}#cand")) else { return Vec::new() };
    p.split('\u{1e}').filter_map(|r| {
        let (n, t) = r.split_once('\u{1f}')?;
        let nums = n.split(',').filter(|x| !x.is_empty()).map(|q| {
            let (a, b) = q.split_once('/')?;
            Some(Q { num: a.parse().ok()?, den: b.parse().ok()? })
        }).collect::<Option<Vec<Q>>>()?;
        Some((t.to_string(), nums))
    }).collect()
}

fn save_pool(cap: &mut Capabilities, sk: &str, pool: &[(String, Vec<Q>)]) {
    let recs: Vec<String> = pool.iter().rev().take(8).rev()
        .map(|(t, n)| format!("{}\u{1f}{t}", n.iter().map(|q| format!("{}/{}", q.num, q.den)).collect::<Vec<_>>().join(",")))
        .collect();
    let _ = cap.put_text(&format!("{sk}#cand"), &recs.join("\u{1e}"), "crocformal-cand", "unconfirmed checked formalizations");
}

/// Guard lines `#guard j num den` (prefix of the stored payload) and the template after them.
fn split_guards(payload: &str) -> (Vec<(usize, Q)>, &str) {
    let mut g = Vec::new();
    let mut rest = payload;
    while let Some(line) = rest.strip_prefix("#guard ") {
        let (l, r) = line.split_once('\n').unwrap_or((line, ""));
        let v: Vec<i128> = l.split(' ').filter_map(|x| x.parse().ok()).collect();
        if let [j, num, den] = v[..] { g.push((j as usize, Q { num, den })); }
        rest = r;
    }
    (g, rest)
}

impl Solver {
    pub fn open(dir: &str) -> Result<Self, String> {
        Ok(Solver { cap: Capabilities::open(dir).map_err(|e| format!("{e:?}"))?, pool: HashMap::new(), tiebreak: std::env::var("CROC_F3").is_ok_and(|v| v == "1") })
    }

    /// Stored capability only (no model call): the confirmed template of the task's skeleton, if its guards hold.
    pub fn lookup(&mut self, text: &str) -> Option<Q> {
        let nums = numbers(text);
        let (payload, _) = self.cap.get_text(&skeleton(text))?;
        let (guards, tpl) = split_guards(&payload);
        if !guards.iter().all(|(j, q)| nums.get(*j) == Some(q)) { return None; }
        instantiate(tpl, text).and_then(|p| p.eval()).map(|(v, _)| v)
    }

    pub fn answer(&mut self, text: &str, model: &mut dyn FnMut(&str) -> String) -> (Option<Q>, Source) {
        let sk = skeleton(text);
        let nums = numbers(text);
        if let Some(v) = self.lookup(text) {
            return (Some(v), Source::Capability);
        }
        let (x1, x2) = (formalize(text, &model(&prompt_f1(text))), formalize(text, &model(&prompt_f2(text))));
        let slots = nums.len();
        // Q13-5: on disagreement a third formalization may complete an agreeing pair (same accepts() rule)
        let dual = accepts(&x1, &x2);
        let x3 = (!dual && self.tiebreak).then(|| formalize(text, &model(&prompt_f3(text))));
        let calls = if x3.is_some() { 3 } else { 2 };
        let value = if dual { x1.value } else {
            x3.as_ref().and_then(|x3| [(&x1, x3), (x3, &x1), (&x2, x3), (x3, &x2)].into_iter().find(|(a, b)| accepts(a, b) && [a, b].iter().all(|x| x.units != crate::units::Verdict::Inconsistent)).and_then(|(a, _)| a.value))
        };
        let ok = value.is_some();
        if !self.pool.contains_key(&sk) {
            let p = load_pool(&mut self.cap, &sk);
            self.pool.insert(sk.clone(), p);
        }
        let pool = self.pool.get_mut(&sk).unwrap();
        let before = pool.len();
        'acc: for x in [&x1, &x2] {
            if let (Some(t), true) = (&x.tpl, (x.covered || dual) && x.value.is_some()) {
                let agree: Vec<&Vec<Q>> = pool.iter().filter(|(old, _)| equivalent(old, t, slots, 8)).map(|(_, n)| n).collect();
                if !agree.is_empty() {
                    let guards: String = unread(t, slots).into_iter()
                        .filter(|&j| agree.iter().all(|n| n.get(j) == nums.get(j)))
                        .map(|j| format!("#guard {j} {} {}\n", nums[j].num, nums[j].den)).collect();
                    let _ = self.cap.put_text(&sk, &format!("{guards}{t}"), "crocformal", "two checked formalizations agree on 8 random points");
                    break 'acc;
                }
                pool.push((t.clone(), nums.clone()));
            }
        }
        if pool.len() != before {
            let p = pool.clone();
            save_pool(&mut self.cap, &sk, &p);
        }
        if ok {
            (value, Source::Model { calls })
        } else {
            (None, Source::Abstain { calls })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn umlaut_spellings_name_the_same_binding() {
        let f = formalize("360 Liter, 110 Liter, 10 pro Minute", "fuellmenge = 360 - 110; answer = füllmenge / 10");
        assert_eq!(f.value.and_then(|q| q.integer()), Some(25));
    }

    #[test]
    fn second_instance_is_answered_without_model() {
        let dir = std::env::temp_dir().join(format!("croc-pipeline-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut s = Solver::open(dir.to_str().unwrap()).unwrap();
        // a fake model: two styles of the same computation
        let mut model = |p: &str| -> String {
            let n = numbers(p);
            let (a, b) = (n[0].integer().unwrap(), n[1].integer().unwrap());
            if p.contains("Lege zuerst") { format!("x = {a}; y = {b}; answer = x*y + x") } else { format!("answer = {a}*({b}+1)") }
        };
        let t1 = "Ein Paket wiegt 7 kg, es gibt 12 Pakete und noch eins.";
        let (v, src) = s.answer(t1, &mut model);
        assert_eq!((v.and_then(|q| q.integer()), src), (Some(91), Source::Model { calls: 2 }));
        let t2 = "Ein Paket wiegt 9 kg, es gibt 15 Pakete und noch eins.";
        let mut never = |_: &str| -> String { panic!("model called for a known structure") };
        let (v, src) = s.answer(t2, &mut never);
        assert_eq!((v.and_then(|q| q.integer()), src), (Some(144), Source::Capability));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn candidates_survive_a_restart_and_confirm_a_distractor() {
        let dir = std::env::temp_dir().join(format!("croc-pipeline-c-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // F1 and F2 differ in form but agree in value; both ignore the age (distractor), so no template from one
        // instance alone unless the forms are equivalent: here only F1 is checked-covered-free, F2 uses another form.
        let mut model = |p: &str| -> String {
            let n = numbers(p);
            let (a, b) = (n[0].integer().unwrap(), n[2].integer().unwrap());
            if p.contains("Lege zuerst") { format!("x = {a}; y = {b}; answer = x*y") } else { format!("answer = {a}*{b}") }
        };
        let t = |a: i64, age: i64, b: i64| format!("Eine Kiste wiegt {a} kg, der Fahrer ist {age} Jahre alt, es gibt {b} Kisten.");
        {
            let mut s = Solver::open(dir.to_str().unwrap()).unwrap();
            assert_eq!(s.answer(&t(3, 40, 7), &mut model).0.and_then(|q| q.integer()), Some(21));
        }
        // new process, other age: confirms across instances, the age is a distractor -> no guard
        {
            let mut s = Solver::open(dir.to_str().unwrap()).unwrap();
            assert_eq!(s.answer(&t(5, 33, 6), &mut model).0.and_then(|q| q.integer()), Some(30));
        }
        let mut s = Solver::open(dir.to_str().unwrap()).unwrap();
        let mut never = |_: &str| -> String { panic!("model called for a known structure") };
        let (v, src) = s.answer(&t(4, 51, 9), &mut never);
        assert_eq!((v.and_then(|q| q.integer()), src), (Some(36), Source::Capability));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unread_structural_number_guards_the_template() {
        let dir = std::env::temp_dir().join(format!("croc-pipeline-g-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut s = Solver::open(dir.to_str().unwrap()).unwrap();
        // the model unrolls "n Jahre" instead of reading n (Q13-1 family 16)
        let mut model = |p: &str| -> String {
            let n = numbers(p);
            let (k, a) = (n[0].integer().unwrap(), n[2].integer().unwrap());
            if p.contains("Lege zuerst") { format!("k = {k}; f = 1 + {a}/100; answer = k*f*f") } else { format!("answer = {k}*(1+{a}/100)*(1+{a}/100)") }
        };
        let (v, _) = s.answer("Betrag 200 Euro, 2 Jahre, 10 Prozent.", &mut model);
        assert_eq!(v.and_then(|q| q.integer()), Some(242));
        let mut never = |_: &str| -> String { panic!("model called for a known structure") };
        let (v, src) = s.answer("Betrag 300 Euro, 2 Jahre, 10 Prozent.", &mut never);
        assert_eq!((v.and_then(|q| q.integer()), src), (Some(363), Source::Capability));
        // n = 3 differs from the guarded value: no capability answer, the model is asked (here: abstains)
        let (v, src) = s.answer("Betrag 200 Euro, 3 Jahre, 10 Prozent.", &mut |_| String::new());
        assert_eq!((v, src), (None, Source::Abstain { calls: 2 }));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn third_formalization_breaks_a_tie_but_not_a_three_way_split() {
        let dir = std::env::temp_dir().join(format!("croc_tie_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut s = Solver::open(dir.to_str().unwrap()).unwrap();
        s.tiebreak = true;
        // F1 misreads, F2 and F3 agree (Q13-5 f28i0 pattern)
        let mut m = |p: &str| if p.contains("Lege zuerst") || p.contains("Ordne jeder") { "a = 6; b = 2; answer = a*b".into() } else { "answer = 6/2".to_string() };
        let (v, src) = s.answer("6 Kisten zu je 2 Flaschen.", &mut m);
        assert_eq!((v.and_then(|q| q.integer()), src), (Some(12), Source::Model { calls: 3 }));
        // all three differ: abstain
        let mut m3 = |p: &str| if p.contains("Lege zuerst") { "answer = 7*3".into() } else if p.contains("Ordne jeder") { "answer = 7-3".into() } else { "answer = 7+3".to_string() };
        let (v, src) = s.answer("7 Kisten mit 3 Flaschen.", &mut m3);
        assert_eq!((v, src), (None, Source::Abstain { calls: 3 }));
        let _ = std::fs::remove_dir_all(&dir);
    }
}