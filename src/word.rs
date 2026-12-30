//! Typed composition of word problems (TC-007F item 1, TC-007G item 4): quantities with units, rates, proportions,
//! percentages and signed amounts are read from the text and combined into one executable program, without a model call.
//!
//! Units are the type system (`units.rs`, Kennedy-style exponent vectors with exact scales): every number takes the unit
//! named after it ("240 Kilometern pro Stunde", "300 g Mehl"), a counted German noun becomes its own base dimension
//! ("3 Äpfel", "12 Reihen"), "pro/je" makes a rate, "N X kosten M Euro" a price per X, "N und M" of one dimension a sum,
//! "um p Prozent reduziert/erhöht/verzinst" a factor. Amounts of one dimension with a sign cue ("bereits", "ab", "Leck")
//! or a sum cue ("insgesamt") are added with their signs. The answer is the product of all groups with exponents ±1
//! whose unit equals the unit the question asks for; every number is used exactly once.
//!
//! Acceptance is strict and stated as what it is: the program is executed only when exactly one well-typed reading
//! exists (unique value); several readings are returned as candidates, none as `None`. A unique typed reading is not a
//! proof that the reading is the intended one; it is a deterministic selection whose program is then executed exactly
//! (RustedDuck SQL and the calculator must agree) and checked by `units::check`.

use crate::calc::Q;
use std::collections::BTreeMap;

type Dims = BTreeMap<u32, i32>;
const YEAR: u32 = 5;

#[derive(Clone, Debug)]
struct Item { base_v: Q, d: Dims, neg: bool, inq: bool, base: bool, fixed: bool, expr: String, label: String, after: String, s: usize, e: usize, pct: Option<(Q, bool)> }

#[derive(Clone, Debug)]
pub struct Solution { pub program: String, pub value: Q, pub unit: String, pub readings: usize }

#[derive(Debug)]
pub enum Outcome { Unique(Solution), Ambiguous(Vec<(String, Q)>), None }

const NEG: &[&str] = &["besetzt", "belegt", "vergeben", "reserviert", "occupied", "taken", "kauft", "bezahlt", "zahlt", "already", "leak", "leaks", "spends", "spent", "buys", "bought", "pays", "paid", "loses", "lost", "sold", "eaten", "eats", "drains", "bereits", "schon", "ab", "ausgegeben", "weniger", "verliert", "verloren", "entnommen", "abgezogen", "weg", "leck", "verkauft", "abgepumpt", "abgegeben"];
const SUM: &[&str] = &["insgesamt", "zusammen", "gesamt", "beide", "alle", "total", "together", "both", "altogether"];
const COST: &[&str] = &["kostet", "kosten", "wiegt", "wiegen", "costs", "cost", "weighs", "weigh"];
/// English words that are not counted nouns after a number
const EN_STOP: &[&str] = &["and", "the", "for", "per", "each", "with", "more", "less", "times", "of", "in", "at", "to", "is", "are", "was", "were", "left", "km/h"];
const DOWN: &[&str] = &["reduced", "discount", "discounted", "cheaper", "decreases", "decreased", "falls", "drops", "reduziert", "gesenkt", "rabatt", "billiger", "sinkt", "fällt", "nachlass", "ermäßigt", "verringert", "abnimmt"];
const UP: &[&str] = &["increased", "increases", "raised", "rises", "grows", "interest", "erhöht", "teurer", "steigt", "aufschlag", "wächst", "zinsen", "verzinst", "zins", "zunimmt", "gesteigert"];
const NOT_NOUN: &[&str] = &["Mal", "Uhr", "Prozent"];

fn q(n: i128, d: i128) -> Q { Q { num: n, den: d } }
fn lit(x: Q) -> String { if x.den == 1 { x.num.to_string() } else { format!("({}/{})", x.num, x.den) } }

fn lemma(w: &str) -> String {
    let w: String = w.to_lowercase().chars().map(|c| match c { 'ä' => 'a', 'ö' => 'o', 'ü' => 'u', c => c }).collect();
    for suf in ["en", "n", "e", "s"] {
        if let Some(s) = w.strip_suffix(suf) { if s.chars().count() >= 3 { return s.to_string(); } }
    }
    w
}

fn clean(w: &str) -> &str { w.trim_matches(|c: char| !c.is_alphanumeric() && c != '%' && c != '€' && c != '/') }

struct Cx { nouns: Vec<String>, en: bool }
impl Cx {
    fn noun(&mut self, w: &str) -> u32 { let l = lemma(w); let i = self.nouns.iter().position(|x| *x == l).unwrap_or_else(|| { self.nouns.push(l); self.nouns.len() - 1 }); 100 + i as u32 }
    /// unit of one word: known unit, else a counted noun (capitalised word), else None
    fn unit(&mut self, w: &str) -> Option<(Dims, Q, String)> {
        let c = clean(w);
        if c.is_empty() { return None; }
        if let Some((d, s, _)) = crate::units::unit_of(c) { return Some((d, s, c.to_string())); }
        let first = c.chars().next()?;
        ((first.is_uppercase() || self.en && c.chars().count() >= 3 && !EN_STOP.contains(&c.to_lowercase().as_str())) && c.chars().all(char::is_alphabetic) && c.chars().count() >= 2 && !NOT_NOUN.contains(&c))
            .then(|| (Dims::from([(self.noun(c), 1)]), q(1, 1), c.to_string()))
    }
}

fn sub(a: &Dims, b: &Dims, k: i32) -> Dims { let mut r = a.clone(); for (c, e) in b { *r.entry(*c).or_insert(0) -= k * e; } r.retain(|_, e| *e != 0); r }

/// byte ranges of the clauses (split at punctuation and at " und ", " aber ", " gleichzeitig ")
fn clause_of(text: &str, at: usize) -> (usize, usize) {
    let lo = text[..at].rfind([',', ';', '.', '!', '?']).map_or(0, |i| i + 1);
    let hi = text[at..].find([',', ';', '.', '!', '?']).map_or(text.len(), |i| at + i);
    let mut a = lo; let mut b = hi;
    for sep in [" und ", " aber ", " gleichzeitig ", " and ", " but ", " while "] {
        if let Some(i) = text[a..at].rfind(sep) { a = a + i + sep.len(); }
        if let Some(i) = text[at..b].find(sep) { b = at + i; }
    }
    (a, b)
}

fn words(s: &str) -> Vec<String> { s.split_whitespace().map(|w| clean(w).to_lowercase()).filter(|w| !w.is_empty()).collect() }

/// Target unit of the question: dims, scale, label.
fn target(text: &str, qs: usize, items: &[Item], cx: &mut Cx) -> Option<(Dims, Q, String)> {
    let raw: Vec<&str> = text[qs..].split_whitespace().collect();
    let w: Vec<String> = raw.iter().map(|x| clean(x).to_lowercase()).collect();
    let has = |x: &str| w.iter().any(|y| y == x);
    let first_label = |dim: u32| items.iter().find(|it| it.d.get(&dim) == Some(&1) && crate::units::unit_of(&it.label).is_some()).map(|it| it.label.clone());
    let pick = |label: Option<String>, dflt: &str| -> Option<(Dims, Q, String)> {
        let l = label.unwrap_or(dflt.into()); let first = l.split('/').next().unwrap_or(&l).to_string();
        let (d, s, _) = crate::units::unit_of(&first)?; Some((d, s, first)) };
    let dollar = items.iter().any(|it| it.d.contains_key(&6));
    let money = || if dollar { pick(None, "dollar").map(|(d, s, _)| (d, s, "Dollar".into())) } else { pick(None, "euro").map(|(d, s, _)| (d, s, "Euro".into())) };
    // "in <unit>" names the unit explicitly
    for i in 0..w.len().saturating_sub(1) {
        if w[i] == "in" { if let Some((mut d, mut s, _)) = crate::units::unit_of(&w[i + 1]) {
            let mut label = clean(raw[i + 1]).to_string();
            // "in Meter pro Minute": a rate
            if i + 3 < w.len() + 1 && w.get(i + 2).is_some_and(|x| x == "pro" || x == "je") { if let Some((pd, ps, _)) = w.get(i + 3).and_then(|x| crate::units::unit_of(x)) {
                d = sub(&d, &pd, 1); s = s.mul(ps.inv()?)?; label = format!("{label} pro {}", clean(raw[i + 3])); } }
            return Some((d, s, label)); } }
    }
    for i in 0..w.len().saturating_sub(1) {
        if matches!(w[i].as_str(), "viele" | "vielen" | "viel" | "wieviel" | "wieviele") || (matches!(w[i].as_str(), "many" | "much") && i > 0 && w[i - 1] == "how") {
            let nx = clean(raw[i + 1]);
            if let Some((d, s, _)) = crate::units::unit_of(nx) { return Some((d, s, nx.to_string())); }
            if matches!(w[i + 1].as_str(), "kostet" | "kosten" | "bezahlt" | "zahlt" | "zahlen" | "does" | "do" | "is" | "are") && (w.iter().any(|x| COST.contains(&x.as_str()) || x == "bezahlt" || x == "zahlt" || x == "zahlen" || x == "pay")) { return money(); }
            // "wie viel Mehl": the unit of the quantity followed by that word
            let lw = lemma(nx);
            if let Some(it) = items.iter().find(|it| words(&it.after).first().is_some_and(|a| lemma(a) == lw)) {
                let (d, s, _) = crate::units::unit_of(&it.label)?; return Some((d, s, it.label.clone()));
            }
            if nx.chars().next().is_some_and(char::is_uppercase) { let id = cx.noun(nx); return Some((Dims::from([(id, 1)]), q(1, 1), nx.to_string())); }
        }
    }
    if ((has("was") || has("what")) && w.iter().any(|x| COST.contains(&x.as_str()))) || (has("wie") && has("teuer")) || (has("how") && has("expensive")) { return money(); }
    if (has("wie") && has("lange")) || (has("how") && has("long")) { return pick(first_label(0).filter(|l| !l.contains('/')).or_else(|| items.iter().find(|it| it.label.contains("/h")).map(|_| "Stunden".into())), "Stunden"); }
    if (has("wie") && has("weit")) || (has("how") && has("far")) { return pick(first_label(1).or_else(|| items.iter().find(|it| it.label.starts_with("km")).map(|_| "km".into())), "Meter"); }
    if (has("wie") && has("schnell")) || (has("how") && has("fast")) {
        let km = items.iter().any(|it| it.label.starts_with("km") || it.label.to_lowercase().starts_with("kilometer"));
        let l = if km { "km/h" } else { "m" };
        let (mut d, mut s, _) = crate::units::unit_of(l)?;
        if !km { let (ds, ss, _) = crate::units::unit_of("s")?; d = sub(&d, &ds, 1); s = s.mul(ss.inv()?)?; }
        return Some((d, s, if km { "km/h".into() } else { "m/s".into() }));
    }
    None
}

/// Read and compose. `None` when the text is not a word problem of this fragment.
pub fn solve(text: &str) -> Outcome {
    if words_quantity(text) { return Outcome::None; }
    match solve_in(text) { Some(o) => o, None => Outcome::None }
}

/// A quantity written as a word that the reading below does not convert ("um ein Drittel billiger", "die Hälfte",
/// "doppelt so viel", "dreifach"): every number must be used, so a text with such a word has no complete reading here
/// ("Ein Buch kostet 24 Euro und wird um ein Drittel billiger" was answered 24).
fn words_quantity(text: &str) -> bool {
    words(text).iter().any(|w| {
        let w = w.to_lowercase();
        w.starts_with("halb") || w.starts_with("hälft") || w.starts_with("doppel") || w.ends_with("fach") || w.ends_with("fache") || w.ends_with("fachen")
            || ["drittel", "viertel", "fünftel", "sechstel", "siebtel", "siebentel", "achtel", "neuntel", "zehntel", "zwölftel"].iter().any(|f| w.ends_with(f))
            || (w.ends_with("stel") && w.len() > 8) || matches!(w.as_str(), "half" | "halves" | "third" | "thirds" | "quarter" | "quarters" | "twice" | "double" | "triple" | "thrice")
    })
}

fn solve_in(text: &str) -> Option<Outcome> {
    let qs = text.rfind(['.', '!']).filter(|&i| text[i..].contains('?')).map_or(0, |i| i + 1);
    if !text.contains('?') { return None; }
    let all = words(text);
    let en = all.iter().any(|w| matches!(w.as_str(), "how" | "what" | "many" | "much" | "the" | "per" | "each"));
    let mut cx = Cx { nouns: Vec::new(), en };
    let mut items: Vec<Item> = Vec::new();
    let spans = crate::formal::number_spans(text);
    if spans.is_empty() || spans.len() > 8 { return None; }
    for &(s, e) in &spans {
        let v = crate::calc::evaluate(&text[s..e].replace(',', "."))?;
        if v.num < 0 { return None; }
        let after: Vec<&str> = text[e..].split_whitespace().take(4).collect();
        let stop = after.first().is_some_and(|w| w.ends_with([',', '.', '?', '!', ';']));
        let (mut d, sc, label) = after.first().and_then(|w| cx.unit(w)).unwrap_or((Dims::new(), q(1, 1), String::new()));
        let pct = { let l = label.to_lowercase(); l.starts_with("prozent") || l.starts_with("percent") || label == "%" };
        let (cs, ce) = clause_of(text, s);
        let cw = words(&text[cs..ce]);
        let prev = text[..s].split_whitespace().last().map(|w| clean(w).to_lowercase()).unwrap_or_default();
        // rate: "N X pro Y" after, "pro Y ... N X" or "ein Y kostet N" before, in the same clause
        let mut per: Option<(Dims, Q)> = None;
        if !stop && after.len() >= 3 && matches!(clean(after[1]).to_lowercase().as_str(), "pro" | "je" | "per") && cx.unit(after[2]).is_some() { per = cx.unit(after[2]).map(|(d, s, _)| (d, s)); }
        let before = words(&text[cs..s]);
        if per.is_none() && !label.is_empty() {
            for wnd in before.windows(2).rev() {
                if matches!(wnd[0].as_str(), "pro" | "je" | "per" | "ein" | "eine" | "einen" | "a" | "one") && (wnd[0] == "pro" || wnd[0] == "je" || wnd[0] == "per" || cw.iter().any(|x| COST.contains(&x.as_str())) || cw.iter().any(|x| x == "kosten")) {
                    let orig = text[cs..s].split_whitespace().find(|x| clean(x).to_lowercase() == wnd[1]).unwrap_or(&wnd[1]);
                    // "ein Liter kostet 2 Euro" is a price per unit; "ein Mantel kostet 80 Euro" names the object
                    let known = crate::units::unit_of(clean(orig)).is_some();
                    if wnd[0] == "pro" || wnd[0] == "je" || wnd[0] == "per" || known { if let Some((pd, ps, _)) = cx.unit(orig) { per = Some((pd, ps)); break; } }
                }
            }
        }
        if pct {
            let sent = { let a = text[..s].rfind(['.', '!', '?']).map_or(0, |i| i + 1); let b = text[e..].find(['.', '!', '?']).map_or(text.len(), |i| e + i); words(&text[a..b]) };
            let down = sent.iter().any(|w| DOWN.contains(&w.as_str())); let up = sent.iter().any(|w| UP.contains(&w.as_str()));
            if down && up { return None; }
            let compound = sent.iter().any(|w| w == "verzinst" || w.starts_with("zins")) && per.as_ref().is_some_and(|(pd, _)| pd.get(&YEAR) == Some(&1));
            let pct_info = Some((v, compound));
            let f = if down { format!("(1 - {}/100)", lit(v)) } else if up { format!("(1 + {}/100)", lit(v)) } else { format!("({}/100)", lit(v)) };
            let fv = if down { q(1, 1).add(v.mul(q(-1, 100))?)? } else if up { q(1, 1).add(v.mul(q(1, 100))?)? } else { v.mul(q(1, 100))? };
            items.push(Item { base_v: fv, d, neg: false, inq: qs > 0 && s >= qs, base: false, fixed: true, expr: f, label, after: String::new(), s, e, pct: pct_info });
            continue;
        }
        // the number as written ("2,5" -> 2.5), so the unit check matches it to its text position
        let src = if v.den == 1 { lit(v) } else { text[s..e].replace(',', ".") };
        let mut expr = if sc == q(1, 1) { src } else { format!("{src} * {}", lit(sc)) };
        let mut bv = v.mul(sc)?;
        if let Some((pd, ps)) = per.clone() { d = sub(&d, &pd, 1); bv = bv.mul(ps.inv()?)?; expr = format!("{expr} / {}", lit(ps)); }
        let mut is_rate = per.is_some();
        // "mit je N X": N X per the counted item named before (12 Reihen mit je 20 Plätzen)
        let each_after = !stop && after.get(1).is_some_and(|x| clean(x).eq_ignore_ascii_case("each"));
        if (prev == "je" || prev == "each" || each_after) && !is_rate {
            if let Some(p) = items.iter().rev().find(|it| it.pct.is_none() && it.d.len() == 1 && it.d.values().all(|&x| x == 1)) { d = sub(&d, &p.d, 1); is_rate = true; }
        }
        let neg = cw.iter().any(|w| NEG.contains(&w.as_str()));
        let base = !is_rate && matches!(prev.as_str(), "auf" | "für" | "pro" | "for" | "per") && s < qs;
        let dimless = d.is_empty();
        let after_s = after.iter().skip(1).copied().collect::<Vec<_>>().join(" ");
        items.push(Item { base_v: bv, d, neg, inq: qs > 0 && s >= qs, base, fixed: dimless, expr: format!("({expr})"), label, after: after_s, s, e, pct: None });
    }
    // "N X und M Y" of one dimension (5 Stunden und 24 Minuten) is one amount
    let mut i = 0;
    while i + 1 < items.len() {
        let (a, b) = (&items[i], &items[i + 1]);
        let gap = text[a.e..b.s].to_lowercase();
        let gap_ok = { let w = words(&gap); w.len() == 2 && (w[1] == "und") };
        if a.pct.is_none() && b.pct.is_none() && !a.d.is_empty() && a.d == b.d && gap_ok && crate::units::unit_of(&a.label).is_some() && crate::units::unit_of(&b.label).is_some() {
            let m = Item { base_v: a.base_v.add(b.base_v)?, expr: format!("({} + {})", a.expr, b.expr), e: b.e, ..a.clone() };
            items[i] = m; items.remove(i + 1);
        } else { i += 1; }
    }
    // "N X kosten M Euro": price M per N X
    let mut i = 0;
    while i + 1 < items.len() {
        let gap = words(&text[items[i].e..items[i + 1].s]);
        let verb = gap.iter().any(|w| COST.contains(&w.as_str()));
        if verb && gap.len() <= 4 && items[i].pct.is_none() && items[i + 1].pct.is_none() && !items[i].d.is_empty() && !items[i + 1].d.is_empty() && !items[i].inq && !items[i + 1].inq {
            let (a, b) = (items[i].clone(), items[i + 1].clone());
            let m = Item { base_v: b.base_v.mul(a.base_v.inv()?)?, d: sub(&b.d, &a.d, 1), expr: format!("({} / {})", b.expr, a.expr), base: false, s: a.s, ..b };
            items[i] = m; items.remove(i + 1);
        } else { i += 1; }
    }
    // compound interest: (1 + p/100) ^ years, consuming the years
    if let Some(k) = items.iter().position(|it| it.pct.is_some_and(|p| p.1)) {
        if let Some(y) = items.iter().position(|it| it.pct.is_none() && it.d == Dims::from([(YEAR, 1)]) && it.base_v.den == 1) {
            let n = items[y].base_v.num; if !(1..=100).contains(&n) { return None; }
            let f = items[k].base_v; let fv = (0..n).try_fold(q(1, 1), |a, _| a.mul(f))?;
            items[k].expr = format!("{} ^ {n}", items[k].expr); items[k].base_v = fv; items.remove(y);
        }
    }
    let (td, ts, tl) = target(text, qs, &items, &mut cx)?;
    // signed sums per dimension (sign or sum cue), else separate amounts
    let sumcue = all.iter().any(|w| SUM.contains(&w.as_str()));
    let mut groups: Vec<Item> = Vec::new();
    let mut used = vec![false; items.len()];
    for a in 0..items.len() {
        if used[a] { continue; }
        let cls: Vec<usize> = (a..items.len()).filter(|&j| !used[j] && items[j].pct.is_none() && !items[j].d.is_empty() && items[j].d == items[a].d).collect();
        let signed = cls.iter().any(|&j| items[j].neg);
        if cls.len() >= 2 && (signed || sumcue) {
            let all_neg = cls.iter().all(|&j| items[j].neg);
            let mut v = q(0, 1); let mut ex = String::new();
            for (n, &j) in cls.iter().enumerate() {
                let minus = items[j].neg && !all_neg;
                v = v.add(if minus { items[j].base_v.neg()? } else { items[j].base_v })?;
                ex += &format!("{}{}", if n == 0 { if minus { "-" } else { "" } } else if minus { " - " } else { " + " }, items[j].expr);
                used[j] = true;
            }
            if v.num <= 0 { return None; }
            let inq = cls.iter().any(|&j| items[j].inq);
            groups.push(Item { base_v: v, expr: format!("({ex})"), inq, base: false, ..items[a].clone() });
        } else { used[a] = true; groups.push(items[a].clone()); }
    }
    if groups.is_empty() || groups.len() > 8 { return None; }
    let mut vals: Vec<(String, Q)> = Vec::new();
    for mask in 0u32..(1 << groups.len()) {
        let ex: Vec<i32> = (0..groups.len()).map(|g| if mask >> g & 1 == 1 { -1 } else { 1 }).collect();
        if groups.iter().zip(&ex).any(|(g, &x)| (g.fixed || g.inq) && x < 0 || g.base && !g.inq && x > 0) { continue; }
        let mut d = Dims::new(); let mut v = q(1, 1);
        for (g, &x) in groups.iter().zip(&ex) { d = sub(&d, &g.d, -x); v = v.mul(if x > 0 { g.base_v } else { g.base_v.inv()? })?; }
        if d != td { continue; }
        let v = v.mul(ts.inv()?)?;
        let mut num: Vec<String> = Vec::new(); let mut den: Vec<String> = Vec::new();
        for (k, &x) in ex.iter().enumerate() { if x > 0 { num.push(format!("g{}", k + 1)) } else { den.push(format!("g{}", k + 1)) } }
        let mut body = num.join(" * "); if body.is_empty() { body = "1".into(); }
        for x in &den { body += &format!(" / {x}"); }
        if ts != q(1, 1) { body += &format!(" / {}", lit(ts)); }
        let prog = groups.iter().enumerate().map(|(k, g)| format!("g{} = {}", k + 1, g.expr)).chain(std::iter::once(format!("answer = {body}"))).collect::<Vec<_>>().join("\n");
        if !vals.iter().any(|(_, w)| *w == v) { vals.push((prog, v)); }
    }
    // nested composition (TC-007F/G continuation): when no single product has the asked unit, a signed sum of products,
    // each product of the asked unit, every group in exactly one product; a product is subtracted when all its groups carry
    // a sign cue ("kauft", "bereits", "spends"), added when none does, rejected when mixed; at least one product is added
    if vals.is_empty() && groups.len() >= 2 && groups.len() <= 7 {
        let k = groups.len();
        let mut part = vec![0usize; k];
        loop {
            let nt = part.iter().max().map_or(0, |m| m + 1);
            if nt >= 2 {
                'ex: for mask in 0u32..(1 << k) {
                    let ex: Vec<i32> = (0..k).map(|g| if mask >> g & 1 == 1 { -1 } else { 1 }).collect();
                    if groups.iter().zip(&ex).any(|(g, &x)| (g.fixed || g.inq) && x < 0 || g.base && !g.inq && x > 0) { continue; }
                    let mut total = q(0, 1); let mut terms: Vec<String> = Vec::new(); let mut plus = false;
                    for t in 0..nt {
                        let mem: Vec<usize> = (0..k).filter(|&g| part[g] == t).collect();
                        let negs = mem.iter().filter(|&&g| groups[g].neg).count();
                        if negs != 0 && negs != mem.len() { continue 'ex; }
                        let mut d = Dims::new(); let mut v = q(1, 1); let mut num: Vec<String> = Vec::new(); let mut den: Vec<String> = Vec::new();
                        for &g in &mem { d = sub(&d, &groups[g].d, -ex[g]); v = match v.mul(if ex[g] > 0 { groups[g].base_v } else { match groups[g].base_v.inv() { Some(x) => x, None => continue 'ex } }) { Some(x) => x, None => continue 'ex };
                            if ex[g] > 0 { num.push(format!("g{}", g + 1)) } else { den.push(format!("g{}", g + 1)) } }
                        if d != td || mem.iter().all(|&g| groups[g].fixed) { continue 'ex; }
                        let neg = negs > 0; plus |= !neg;
                        total = match total.add(if neg { match v.neg() { Some(x) => x, None => continue 'ex } } else { v }) { Some(x) => x, None => continue 'ex };
                        let mut b = if num.is_empty() { "1".to_string() } else { num.join(" * ") }; for x in &den { b += &format!(" / {x}"); }
                        terms.push(format!("{}({b})", if neg { "- " } else if terms.is_empty() { "" } else { "+ " }));
                    }
                    if !plus || total.num <= 0 { continue; }
                    let Some(v) = total.mul(match ts.inv() { Some(x) => x, None => continue }) else { continue };
                    let mut body = format!("({})", terms.join(" ").trim_start_matches("+ "));
                    if ts != q(1, 1) { body += &format!(" / {}", lit(ts)); }
                    let prog = groups.iter().enumerate().map(|(i, g)| format!("g{} = {}", i + 1, g.expr)).chain(std::iter::once(format!("answer = {body}"))).collect::<Vec<_>>().join("\n");
                    if !vals.iter().any(|(_, w)| *w == v) { vals.push((prog, v)); }
                }
            }
            // next set partition (restricted growth string)
            let mut i = k - 1;
            loop {
                if i == 0 { break; }
                let mx = part[..i].iter().max().copied().unwrap_or(0);
                if part[i] <= mx { part[i] += 1; for j in i + 1..k { part[j] = 0; } break; }
                i -= 1;
            }
            if i == 0 { break; }
        }
    }
    Some(match vals.len() {
        0 => Outcome::None,
        1 => { let (program, value) = vals.pop()?; Outcome::Unique(Solution { program, value, unit: tl, readings: 1 }) }
        _ => Outcome::Ambiguous(vals),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn quantity_words_have_no_reading() {
        assert!(matches!(solve("Ein Buch kostet 24 Euro und wird um ein Drittel billiger. Was kostet es jetzt in Euro?"), Outcome::None));
        assert!(matches!(solve("Ein Hemd kostet 40 Euro und wird um 25 Prozent reduziert. Wie viel kostet es jetzt?"), Outcome::Unique(_)));
    }
    fn val(t: &str) -> Option<(String, String)> {
        match solve(t) {
            Outcome::Unique(s) => {
                let p = crate::formal::Program::parse(&s.program).expect("program parses");
                let (v, _) = p.eval().expect("evaluates");
                assert_eq!(v, s.value, "program value = composed value");
                assert_ne!(crate::units::check(t, &p), crate::units::Verdict::Inconsistent, "units: {}", s.program);
                Some((v.to_string(), s.unit))
            }
            _ => None,
        }
    }
    #[test]
    fn composes_ordinary_word_problems() {
        let c = |t: &str, v: &str, u: &str| assert_eq!(val(t), Some((v.into(), u.into())), "{t}");
        c("Ein Zug fährt 5 Stunden und 24 Minuten lang mit 240 Kilometern pro Stunde. Wie viele Meter legt er zurück?", "1296000", "Meter");
        c("Ein Auto verbraucht 8 Liter Benzin auf 100 km, ein Liter kostet 2 Euro. Es fährt 450 km. Wie viele Euro kostet das Benzin?", "72", "Euro");
        c("Ein Becken fasst 330 Liter und enthält bereits 60 Liter. Pro Minute fließen 11 Liter zu, gleichzeitig laufen durch ein Leck 2 Liter pro Minute ab. Nach wie vielen Minuten ist das Becken voll?", "30", "Minuten");
        c("Ein Betrag von 60000 Euro wird 3 Jahre lang mit 20 Prozent pro Jahr verzinst. Wie viele Cent beträgt das Endkapital?", "10368000", "Cent");
        c("Ein Mantel kostet 80 Euro und wird um 25 Prozent reduziert. Wie viele Euro kostet er dann?", "60", "Euro");
        c("3 Äpfel kosten 2 Euro. Was kosten 7 Äpfel?", "14/3", "Euro");
        c("Für 4 Personen braucht man 300 g Mehl. Wie viel Mehl braucht man für 10 Personen?", "750", "g");
        c("Wie lange braucht ein Auto für 300 km bei 60 km/h?", "5", "Stunden");
        c("Ein Läufer schafft 10 km in 50 Minuten. Wie schnell ist er in km/h?", "12", "km/h");
        c("Ein Kino hat 12 Reihen mit je 20 Plätzen. Wie viele Plätze gibt es?", "240", "Plätze");
        c("Ein Radfahrer fährt 3 Stunden mit 18 km/h. Wie weit fährt er?", "54", "km");
        c("Ein Bus hat 40 Sitze. 25 Sitze sind bereits besetzt. Wie viele Sitze sind frei?", "15", "Sitze");
        c("Lisa hat 12 Euro und Tom hat 8 Euro. Wie viel Euro haben beide zusammen?", "20", "Euro");
        c("Ein Schwimmer schwimmt 1500 Meter in 25 Minuten. Wie schnell ist er in Meter pro Minute?", "60", "Meter pro Minute");
        // nested and mixed (sum of products), conversion, English
        c("Anna hat 20 Euro. Sie kauft 3 Hefte für je 2 Euro. Wie viel Euro hat sie übrig?", "14", "Euro");
        c("Ein Kino hat 12 Reihen mit je 20 Plätzen. 35 Plätze sind besetzt. Wie viele Plätze sind frei?", "205", "Plätze");
        c("Wie viele Minuten sind 2,5 Stunden?", "150", "Minuten");
        c("A train travels 3 hours at 80 km/h. How many kilometers does it travel?", "240", "kilometers");
        c("3 apples cost 2 euros. How much do 7 apples cost?", "14/3", "Euro");
    }
    #[test]
    fn types_areas_and_volumes() {
        assert_eq!(val("Ein Garten ist 12 Meter lang und 8 Meter breit. Wie viele Quadratmeter hat er?").map(|x| x.0), Some("96".into()));
        assert_eq!(val("Ein Becken ist 4 Meter lang, 3 Meter breit und 2 Meter tief. Wie viele Kubikmeter fasst es?").map(|x| x.0), Some("24".into()));
    }
    #[test]
    fn declines_what_it_cannot_type() {
        for t in ["Anna hat 5 Äpfel, Bert hat 3 Äpfel. Welche Farbe haben sie?", "Peter ist 3 Jahre älter als Anna, die 10 ist. Wie alt ist Peter?",
                  "Wie spät ist es?"] {
            assert!(val(t).is_none(), "{t}");
        }
    }
}

#[cfg(test)]
#[test]
#[ignore]
fn probe() { for t in std::env::var("CROC_WORD_PROBE").unwrap_or_default().split('|') { let o = solve(t); if let Outcome::Unique(w) = &o { let p = crate::formal::Program::parse(&w.program).unwrap(); eprintln!("units {:?} sql {:?} calc {:?}", crate::units::check(t, &p), crate::sqlexec::execute(&p).map(|x| x.0), p.eval().map(|x| x.0)); } eprintln!("{t}\n  -> {o:?}"); } }
