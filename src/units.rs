//! Unit consistency of one formalization (Q13-11): an independent, exact check that needs no second model call.
//!
//! Units-of-measure inference as in Kennedy's dimension types (equations over the exponent group), extended by
//! scale coordinates: a unit is a vector of exponents over base dimensions plus the prime exponents of its scale
//! (h = 3600 s, km = 1000 m, % = 1/100), so every unit equation is linear over Q.
//! - Text numbers take the unit named right after them ("5 Stunden", "240 Kilometern pro Stunde"); money is soft
//!   (Euro times a free unit, because "kostet 2 Euro" is often a price per item); unknown words leave the unit free.
//! - The question names the target unit ("Wie viele Meter").
//! - A program constant is either a pure number (unit 1) or a conversion factor (scale 1/c, dimension free);
//!   standard conversion magnitudes (60, 3600, 24, 7, 12, 1000, 100, 3.6, 365, 52, 86400) are conversions only.
//! - `a + b` and the target give equations; `*`, `/`, `^n` add exponents.
//! Inconsistent = no choice per constant solves the system. Free units never constrain, so this is a filter:
//! Inconsistent is evidence of an error; Consistent proves nothing.

use crate::calc::{evaluate_with, Q};
use crate::formal::Program;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Coord {
    Dim(u8),
    Prime(u64),
}

type Vecq = HashMap<Coord, Q>;

const SEC: u8 = 0;
const METER: u8 = 1;
const LITER: u8 = 2;
const EURO: u8 = 3;
const GRAM: u8 = 4;
const YEAR: u8 = 5;
const DOLLAR: u8 = 6;

fn q(n: i128, d: i128) -> Q {
    Q { num: n, den: d }
}

fn add_into(a: &mut Vecq, b: &Vecq, k: Q) -> Option<()> {
    for (c, v) in b {
        let e = a.entry(*c).or_insert(q(0, 1));
        *e = e.add(v.mul(k)?)?;
    }
    a.retain(|_, v| v.num != 0);
    Some(())
}

/// Prime exponents of a positive rational (trial division; a large cofactor counts as one "prime").
fn prime_exps(x: Q) -> Option<Vecq> {
    if x.num <= 0 {
        return None;
    }
    let mut out = Vecq::new();
    for (mut n, sign) in [(x.num as u128, 1i128), (x.den as u128, -1)] {
        let mut p = 2u128;
        while p * p <= n && p < 100_000 {
            while n % p == 0 {
                n /= p;
                add_into(&mut out, &Vecq::from([(Coord::Prime(p as u64), q(sign, 1))]), q(1, 1))?;
            }
            p += 1;
        }
        if n > 1 {
            add_into(&mut out, &Vecq::from([(Coord::Prime(n as u64), q(sign, 1))]), q(1, 1))?;
        }
    }
    Some(out)
}

fn unit(dim: Option<u8>, scale: Q) -> Vecq {
    let mut v = prime_exps(scale).unwrap_or_default();
    if let Some(d) = dim {
        v.insert(Coord::Dim(d), q(1, 1));
    }
    v
}

/// Unit of a German word (prefix match on the lowercase word); `soft` for money.
fn word_unit(w: &str) -> Option<(Vecq, bool)> {
    let w = w.trim_matches(|c: char| !c.is_alphanumeric() && c != '%' && c != '€' && c != '/').to_lowercase();
    let pre = |p: &str| w.starts_with(p);
    Some(match () {
        _ if w == "km/h" => {
            let mut v = unit(Some(METER), q(1000, 1));
            add_into(&mut v, &unit(Some(SEC), q(3600, 1)), q(-1, 1))?;
            (v, false)
        }
        _ if pre("stunde") || pre("hour") || w == "std" || w == "h" || w == "hrs" => (unit(Some(SEC), q(3600, 1)), false),
        _ if pre("minute") || w == "min" => (unit(Some(SEC), q(60, 1)), false),
        _ if pre("sekunde") || w == "second" || w == "seconds" || w == "sec" || w == "s" => (unit(Some(SEC), q(1, 1)), false),
        _ if w == "tag" || w == "tage" || w == "tagen" || w == "tages" || w == "day" || w == "days" => (unit(Some(SEC), q(86400, 1)), false),
        _ if pre("woche") || w == "week" || w == "weeks" => (unit(Some(SEC), q(604800, 1)), false),
        _ if pre("monat") || w == "month" || w == "months" => (unit(Some(YEAR), q(1, 12)), false),
        _ if w == "jahr" || w == "jahre" || w == "jahren" || w == "jahres" || w == "year" || w == "years" => (unit(Some(YEAR), q(1, 1)), false),
        // areas and volumes: the length dimension squared or cubed ("Quadratmeter", "m²", "Kubikmeter")
        _ if pre("quadratmeter") || pre("square met") || w == "m²" || w == "m2" || w == "qm" => { let mut v = Vecq::new(); v.insert(Coord::Dim(METER), q(2, 1)); (v, false) }
        _ if pre("kubikmeter") || pre("cubic met") || w == "m³" || w == "m3" => { let mut v = Vecq::new(); v.insert(Coord::Dim(METER), q(3, 1)); (v, false) }
        _ if pre("kilometer") || pre("kilometre") || w == "km" => (unit(Some(METER), q(1000, 1)), false),
        _ if pre("zentimeter") || pre("centimet") || w == "cm" => (unit(Some(METER), q(1, 100)), false),
        _ if pre("meter") || pre("metre") || w == "m" => (unit(Some(METER), q(1, 1)), false),
        _ if pre("milliliter") || pre("millilitre") || w == "ml" => (unit(Some(LITER), q(1, 1000)), false),
        _ if pre("liter") || pre("litre") || w == "l" => (unit(Some(LITER), q(1, 1)), false),
        _ if pre("kilogram") || w == "kg" => (unit(Some(GRAM), q(1000, 1)), false),
        _ if pre("gram") || w == "g" => (unit(Some(GRAM), q(1, 1)), false),
        _ if pre("euro") || w == "€" => (unit(Some(EURO), q(1, 1)), true),
        _ if pre("dollar") || w == "$" => (unit(Some(DOLLAR), q(1, 1)), true),
        _ if pre("cent") => (unit(Some(EURO), q(1, 100)), true),
        _ if pre("prozent") || pre("percent") || w == "%" => (unit(None, q(1, 100)), false),
        _ => return None,
    })
}

/// Unit of a word as (base-dimension exponents, scale to the base unit, soft money flag), for the typed word-problem
/// composer (`word.rs`); same table as `word_unit`, so both products of a unit word agree.
pub(crate) fn unit_of(w: &str) -> Option<(std::collections::BTreeMap<u32, i32>, Q, bool)> {
    let (v, soft) = word_unit(w)?;
    let mut dims = std::collections::BTreeMap::new();
    let mut scale = q(1, 1);
    for (c, e) in &v {
        if e.den != 1 { return None; }
        match c {
            Coord::Dim(d) => { dims.insert(*d as u32, e.num as i32); }
            Coord::Prime(p) => {
                let pk = (0..e.num.unsigned_abs()).try_fold(q(1, 1), |a, _| a.mul(q(*p as i128, 1)))?;
                scale = scale.mul(if e.num < 0 { pk.inv()? } else { pk })?;
            }
        }
    }
    Some((dims, scale, soft))
}

/// Number tokens of the text with byte ranges, in the order of `formal::numbers`.
fn number_spans(text: &str) -> Vec<(Q, usize, usize)> {
    crate::formal::number_spans(text)
        .into_iter()
        .filter_map(|(s, e)| Some((crate::calc::evaluate(&text[s..e].replace(',', "."))?, s, e)))
        .collect()
}

/// Unit after each text number: (unit, soft) or None (free).
fn tags(text: &str) -> Vec<(Q, Option<(Vecq, bool)>)> {
    number_spans(text)
        .into_iter()
        .map(|(v, start, end)| {
            let words: Vec<&str> = text[end..].split_whitespace().take(3).collect();
            let mut t = words.first().and_then(|w| word_unit(w));
            let pct = words.first().is_some_and(|w| w.to_lowercase().starts_with("prozent") || *w == "%");
            // "X pro Y" after the number, or "Pro Y ... N X" earlier in the same clause (Q13-11 f20)
            let before: Vec<&str> = text[..start].rsplit([',', '.', ';']).next().unwrap_or("").split_whitespace().collect();
            let per_before = before.windows(2).rev().find(|w| w[0].eq_ignore_ascii_case("pro") || w[0].eq_ignore_ascii_case("je")).and_then(|w| word_unit(w[1]));
            let per_after = match (words.get(1), words.get(2)) {
                (Some(p), Some(w2)) if *p == "pro" || *p == "je" => word_unit(w2),
                _ => None,
            };
            // a percentage per period stays a percentage (Q13-11 f16: "20 Prozent pro Jahr")
            if let (Some((u, _)), false, Some((d, _))) = (&mut t, pct, per_after.or(per_before)) {
                let _ = add_into(u, &d, q(-1, 1));
            }
            (v, t)
        })
        .collect()
}

/// True if the question names the unit of its answer ("Wie viele Quadratmeter ...").
pub fn asks_unit(text: &str) -> bool { target(text).is_some() }

/// Target unit from the question ("Wie viele Meter ...?", "... in Euro?").
fn target(text: &str) -> Option<Vecq> {
    let qs = text.rsplit(['.', '!']).find(|s| s.contains('?')).unwrap_or(text);
    let w: Vec<&str> = qs.split_whitespace().collect();
    for i in 0..w.len().saturating_sub(1) {
        let a = w[i].to_lowercase();
        if a == "viele" || a == "vielen" || a == "viel" || a == "wieviel" || a == "wieviele" || a == "in" {
            if let Some((mut u, false)) = word_unit(w[i + 1]) {
                // "in Meter pro Minute": a rate
                if let (Some(p), Some(y)) = (w.get(i + 2), w.get(i + 3)) {
                    if p.eq_ignore_ascii_case("pro") || p.eq_ignore_ascii_case("je") { if let Some((d, _)) = word_unit(y) { add_into(&mut u, &d, q(-1, 1))?; } }
                }
                return Some(u);
            }
        }
    }
    None
}

/// Unit expression: constant vector plus variables with coefficients.
#[derive(Clone, Default)]
struct Lin {
    k: Vecq,
    vars: HashMap<usize, Q>,
}

impl Lin {
    fn scaled_add(&mut self, o: &Lin, f: Q) -> Option<()> {
        add_into(&mut self.k, &o.k, f)?;
        for (v, c) in &o.vars {
            let e = self.vars.entry(*v).or_insert(q(0, 1));
            *e = e.add(c.mul(f)?)?;
        }
        self.vars.retain(|_, c| c.num != 0);
        Some(())
    }
}

struct Ctx<'a> {
    env: HashMap<String, (Lin, Option<Q>)>,
    text_vars: Vec<(Q, Option<(Vecq, bool)>)>,
    nvars: usize,
    eqs: Vec<Lin>, // each = 0
    consts: Vec<(usize, Q)>,
    vals: &'a HashMap<String, Q>,
}

impl Ctx<'_> {
    fn fresh(&mut self) -> usize {
        self.nvars += 1;
        self.nvars - 1
    }
    fn literal(&mut self, v: Q) -> Lin {
        let hits: Vec<usize> = (0..self.text_vars.len()).filter(|&j| self.text_vars[j].0 == v).collect();
        let pct = |j: usize| matches!(&self.text_vars[j].1, Some((u, _)) if u.len() == 2 && u.get(&Coord::Prime(2)) == Some(&q(-2, 1)) && u.get(&Coord::Prime(5)) == Some(&q(-2, 1)));
        if let [j] = hits.as_slice() {
            let mut l = Lin::default();
            match self.text_vars[*j].1.clone() {
                Some((u, soft)) => {
                    l.k = u;
                    if soft {
                        let f = self.fresh();
                        l.vars.insert(f, q(1, 1));
                    }
                }
                None => {
                    let f = self.fresh();
                    l.vars.insert(f, q(1, 1));
                }
            }
            return l;
        }
        if hits.len() > 1 {
            let f = self.fresh();
            return Lin { k: Vecq::new(), vars: HashMap::from([(f, q(1, 1))]) };
        }
        // a percentage written as rate p/100 or factor 1 +- p/100: dimensionless, scale 1
        let is_alias = (0..self.text_vars.len()).filter(|&j| pct(j)).any(|j| {
            let r = self.text_vars[j].0.mul(q(1, 100));
            [r, r.and_then(|r| q(1, 1).add(r)), r.and_then(|r| r.neg()).and_then(|n| q(1, 1).add(n))].contains(&Some(v))
        });
        if is_alias {
            return Lin::default();
        }
        let c = self.fresh();
        self.consts.push((c, v));
        Lin { k: Vecq::new(), vars: HashMap::from([(c, q(1, 1))]) }
    }

    fn expr(&mut self, b: &[u8], i: &mut usize) -> Option<(Lin, Option<Q>)> {
        let (mut l, mut v) = self.term(b, i)?;
        while let Some(&c) = b.get(*i) {
            if c != b'+' && c != b'-' {
                break;
            }
            *i += 1;
            let (r, rv) = self.term(b, i)?;
            let mut e = l.clone();
            e.scaled_add(&r, q(-1, 1))?;
            self.eqs.push(e);
            v = match (v, rv) {
                (Some(a), Some(x)) => if c == b'+' { a.add(x) } else { x.neg().and_then(|n| a.add(n)) },
                _ => None,
            };
            let _ = &mut l;
        }
        Some((l, v))
    }
    fn term(&mut self, b: &[u8], i: &mut usize) -> Option<(Lin, Option<Q>)> {
        let (mut l, mut v) = self.power(b, i)?;
        while let Some(&c) = b.get(*i) {
            if c != b'*' && c != b'/' || b.get(*i + 1) == Some(&b'*') {
                break;
            }
            *i += 1;
            let (r, rv) = self.power(b, i)?;
            l.scaled_add(&r, if c == b'*' { q(1, 1) } else { q(-1, 1) })?;
            v = match (v, rv) {
                (Some(a), Some(x)) => if c == b'*' { a.mul(x) } else { x.inv().and_then(|y| a.mul(y)) },
                _ => None,
            };
        }
        Some((l, v))
    }
    fn power(&mut self, b: &[u8], i: &mut usize) -> Option<(Lin, Option<Q>)> {
        let (base, bv) = self.factor(b, i)?;
        let op = match (b.get(*i), b.get(*i + 1)) {
            (Some(b'^'), _) => 1,
            (Some(b'*'), Some(b'*')) => 2,
            _ => return Some((base, bv)),
        };
        *i += op;
        let (e, ev) = self.power(b, i)?;
        let n = ev?.integer()?;
        let _ = e; // an exponent counts periods ("3 Jahre"): its unit is not constrained (Q13-11 f16)
        let mut l = Lin::default();
        l.scaled_add(&base, q(n, 1))?;
        let v = bv.and_then(|x| crate::calc::evaluate_with(&format!("x^{n}"), &|_| Some(x)));
        Some((l, v))
    }
    fn factor(&mut self, b: &[u8], i: &mut usize) -> Option<(Lin, Option<Q>)> {
        match *b.get(*i)? {
            b'-' => {
                *i += 1;
                let (l, v) = self.factor(b, i)?;
                Some((l, v.and_then(|x| x.neg())))
            }
            b'(' => {
                *i += 1;
                let r = self.expr(b, i)?;
                (b.get(*i) == Some(&b')')).then(|| *i += 1)?;
                Some(r)
            }
            c if c.is_ascii_lowercase() || c == b'_' => {
                let s = *i;
                while b.get(*i).is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'_') {
                    *i += 1;
                }
                let n = std::str::from_utf8(&b[s..*i]).ok()?;
                self.env.get(n).cloned()
            }
            _ => {
                let s = *i;
                while b.get(*i).is_some_and(|c| c.is_ascii_digit() || *c == b'.') {
                    *i += 1;
                }
                let v = evaluate_with(std::str::from_utf8(&b[s..*i]).ok()?, &|_| None)?;
                Some((self.literal(v), Some(v)))
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Consistent,
    Inconsistent,
    /// not decided (unparsed statement, too many constants, overflow)
    Unknown,
}

/// Solvability of `rows` (sparse over variables) = rhs, exactly over Q.
fn solvable(mut rows: Vec<(HashMap<usize, Q>, Q)>) -> Option<bool> {
    let mut piv: Vec<(usize, HashMap<usize, Q>, Q)> = Vec::new();
    for (mut r, mut c) in rows.drain(..) {
        for (pv, pr, pc) in &piv {
            if let Some(&f) = r.get(pv) {
                for (v, x) in pr {
                    let e = r.entry(*v).or_insert(q(0, 1));
                    *e = e.add(x.mul(f)?.neg()?)?;
                }
                c = c.add(pc.mul(f)?.neg()?)?;
                r.retain(|_, x| x.num != 0);
            }
        }
        match r.iter().next().map(|(v, x)| (*v, *x)) {
            None if c.num != 0 => return Some(false),
            None => {}
            Some((v, x)) => {
                let inv = x.inv()?;
                let r: HashMap<usize, Q> = r.into_iter().map(|(k, y)| Some((k, y.mul(inv)?))).collect::<Option<_>>()?;
                let c = c.mul(inv)?;
                // keep earlier pivots reduced in v
                for (_, pr, pc) in piv.iter_mut() {
                    if let Some(&f) = pr.get(&v) {
                        for (k, y) in &r {
                            let e = pr.entry(*k).or_insert(q(0, 1));
                            *e = e.add(y.mul(f)?.neg()?)?;
                        }
                        *pc = pc.add(c.mul(f)?.neg()?)?;
                        pr.retain(|_, y| y.num != 0);
                    }
                }
                piv.push((v, r, c));
            }
        }
    }
    Some(true)
}

fn is_conversion_magnitude(c: Q) -> bool {
    [(60, 1), (3600, 1), (24, 1), (7, 1), (12, 1), (1000, 1), (100, 1), (18, 5), (365, 1), (52, 1), (86400, 1)].iter().any(|&(n, d)| c == q(n, d))
}

/// Unit consistency of program `p` for task `text`.
pub fn check(text: &str, p: &Program) -> Verdict {
    let Some((_, _)) = p.eval() else { return Verdict::Unknown };
    let live = p.live();
    let vals = HashMap::new();
    let mut cx = Ctx { env: HashMap::new(), text_vars: tags(text), nvars: 0, eqs: Vec::new(), consts: Vec::new(), vals: &vals };
    let _ = cx.vals;
    for (k, (n, e)) in p.stmts.iter().enumerate() {
        if !live.contains(&k) {
            continue;
        }
        let e = e.trim();
        let r = if e.trim_start().strip_prefix("count").is_some_and(|r| r.trim_start().starts_with('[')) {
            Some((Lin::default(), None))
        } else if let Some(eq) = e.strip_prefix("solve(").and_then(|r| r.strip_suffix(')')) {
            let u = cx.fresh();
            cx.env.insert(n.clone(), (Lin { k: Vecq::new(), vars: HashMap::from([(u, q(1, 1))]) }, None));
            let Some((l, r)) = eq.split_once("==").or_else(|| eq.split_once('=')) else { return Verdict::Unknown };
            let mut sides = Vec::new();
            for s in [l, r] {
                let b: Vec<u8> = s.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
                let mut i = 0;
                match cx.expr(&b, &mut i) {
                    Some((x, _)) if i == b.len() => sides.push(x),
                    _ => return Verdict::Unknown,
                }
            }
            let mut d = sides[0].clone();
            if d.scaled_add(&sides[1], q(-1, 1)).is_none() {
                return Verdict::Unknown;
            }
            cx.eqs.push(d);
            Some((Lin { k: Vecq::new(), vars: HashMap::from([(u, q(1, 1))]) }, None))
        } else {
            let b: Vec<u8> = e.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
            let mut i = 0;
            cx.expr(&b, &mut i).filter(|_| i == b.len())
        };
        let Some(r) = r else { return Verdict::Unknown };
        cx.env.insert(n.clone(), r);
    }
    let Some((ans, _)) = cx.env.get("answer").cloned() else { return Verdict::Unknown };
    if let Some(t) = target(text) {
        let mut e = ans.clone();
        if add_into(&mut e.k, &t, q(-1, 1)).is_none() {
            return Verdict::Unknown;
        }
        cx.eqs.push(e);
    }
    let k = cx.consts.len();
    if k > 10 {
        return Verdict::Unknown;
    }
    let mut coords: Vec<Coord> = cx.eqs.iter().flat_map(|e| e.k.keys().copied()).collect();
    let mut cexp = Vec::new();
    for (_, c) in &cx.consts {
        let Some(ex) = (if c.num > 0 { prime_exps(*c) } else { c.neg().and_then(prime_exps) }) else { return Verdict::Unknown };
        coords.extend(ex.keys().copied());
        cexp.push(ex);
    }
    coords.sort();
    coords.dedup();
    let mut unknown = false;
    'choice: for mask in 0u32..1 << k {
        for &cd in &coords {
            let mut rows: Vec<(HashMap<usize, Q>, Q)> = cx.eqs.iter().map(|e| (e.vars.clone(), e.k.get(&cd).copied().unwrap_or(q(0, 1)).neg().unwrap())).collect();
            for (j, (var, c)) in cx.consts.iter().enumerate() {
                let conv = mask >> j & 1 == 1;
                // a constant with a standard conversion magnitude is a conversion, never a pure factor
                if !conv && is_conversion_magnitude(*c) {
                    continue 'choice;
                }
                match (conv, cd) {
                    (false, _) => rows.push((HashMap::from([(*var, q(1, 1))]), q(0, 1))),
                    // conversion factor c: scale exponents = -exponents(c)
                    (true, Coord::Prime(_)) => rows.push((HashMap::from([(*var, q(1, 1))]), cexp[j].get(&cd).copied().unwrap_or(q(0, 1)).neg().unwrap())),
                    (true, Coord::Dim(_)) => {}
                }
            }
            match solvable(rows) {
                Some(true) => {}
                Some(false) => continue 'choice,
                None => {
                    unknown = true;
                    continue 'choice;
                }
            }
        }
        return Verdict::Consistent;
    }
    if unknown { Verdict::Unknown } else { Verdict::Inconsistent }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(text: &str, prog: &str) -> Verdict {
        check(text, &Program::parse(&prog.replace(';', "\n")).unwrap())
    }

    const ZUG: &str = "Ein Zug fährt 5 Stunden und 24 Minuten lang mit 240 Kilometern pro Stunde. Wie viele Meter legt er zurück?";

    #[test]
    fn hours_times_metres_per_second_is_flagged() {
        // Q13-8 f15i0: F1 right, F2/F3 the shared unit error
        assert_eq!(v(ZUG, "stunden = 5; minuten = 24; geschwindigkeit = 240; gesamt = stunden + minuten / 60; km = geschwindigkeit * gesamt; answer = km * 1000"), Verdict::Consistent);
        assert_eq!(v(ZUG, "t_h = 5; t_m = 24; v = 240; t = t_h + t_m / 60; v_ms = v / 3.6; answer = t * v_ms"), Verdict::Inconsistent);
        assert_eq!(v(ZUG, "a = 5; b = 24; c = 240; t = a + b / 60; vms = c * 1000 / 60 / 60; answer = vms * t"), Verdict::Inconsistent);
    }

    #[test]
    fn prices_per_item_and_percentages_stay_consistent() {
        let t = "Es verbraucht 8 Liter Benzin auf 100 km, ein Liter kostet 2 Euro. Es fährt 450 km. Wie viele Euro kostet das Benzin?";
        assert_eq!(v(t, "liter = 450 / 100 * 8; answer = liter * 2"), Verdict::Consistent);
        let t = "Ein Mantel kostet 80 Euro und wird um 25 Prozent reduziert. Wie viele Euro kostet er dann?";
        assert_eq!(v(t, "answer = 80 * (1 - 25/100)"), Verdict::Consistent);
        assert_eq!(v(t, "answer = 80 * 0.75"), Verdict::Consistent);
        // adding minutes to hours without conversion
        assert_eq!(v(ZUG, "t = 5 + 24; answer = t * 240 * 1000"), Verdict::Inconsistent);
    }

    #[test]
    fn rates_named_before_the_number_and_percent_per_year() {
        let t = "Ein Becken fasst 330 Liter und enthält bereits 60 Liter. Pro Minute fließen 11 Liter zu, gleichzeitig laufen durch ein Leck 2 Liter pro Minute ab. Nach wie vielen Minuten ist das Becken voll?";
        assert_eq!(v(t, "rest = 330 - 60; netto = 11 - 2; answer = rest / netto"), Verdict::Consistent);
        let t = "Ein Betrag von 60000 Euro wird 3 Jahre lang mit 20 Prozent pro Jahr verzinst. Wie viele Cent beträgt das Endkapital?";
        assert_eq!(v(t, "rate = 0.20; years = 3; factor = 1 + rate; answer = 60000 * factor ^ years * 100"), Verdict::Consistent);
    }
}