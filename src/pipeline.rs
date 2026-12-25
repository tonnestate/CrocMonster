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

pub fn prompt_f1(text: &str) -> String {
    format!("{text} {SYNTAX} {EX1}")
}
pub fn prompt_f2(text: &str) -> String {
    format!("{text} {SYNTAX} {EX2}")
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
    Formalized { value, covered, unused, tpl }
}

pub struct Solver {
    pub cap: Capabilities,
    // checked candidate templates per skeleton, not yet confirmed by a second one
    pool: HashMap<String, Vec<String>>,
}

impl Solver {
    pub fn open(dir: &str) -> Result<Self, String> {
        Ok(Solver { cap: Capabilities::open(dir).map_err(|e| format!("{e:?}"))?, pool: HashMap::new() })
    }

    pub fn answer(&mut self, text: &str, model: &mut dyn FnMut(&str) -> String) -> (Option<Q>, Source) {
        let sk = skeleton(text);
        if let Some((tpl, _)) = self.cap.get_text(&sk) {
            if let Some((v, _)) = instantiate(&tpl, text).and_then(|p| p.eval()) {
                return (Some(v), Source::Capability);
            }
        }
        let (x1, x2) = (formalize(text, &model(&prompt_f1(text))), formalize(text, &model(&prompt_f2(text))));
        let slots = numbers(text).len();
        let ok = accepts(&x1, &x2);
        let pool = self.pool.entry(sk.clone()).or_default();
        'acc: for x in [&x1, &x2] {
            if let (Some(t), true) = (&x.tpl, (x.covered || ok) && x.value.is_some()) {
                for old in pool.iter() {
                    if equivalent(old, t, slots, 8) {
                        let _ = self.cap.put_text(&sk, t, "crocformal", "two checked formalizations agree on 8 random points");
                        break 'acc;
                    }
                }
                pool.push(t.clone());
            }
        }
        if ok {
            (x1.value, Source::Model { calls: 2 })
        } else {
            (None, Source::Abstain { calls: 2 })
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
}
