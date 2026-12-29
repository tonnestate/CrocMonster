//! Exact equivalence of two templates in the rational-arithmetic fragment (TC-007 item 6).
//!
//! A template whose statements use only numbers, slots `$k`, earlier bindings, `+ - * /`, parentheses and integer
//! powers denotes a rational function of the slots. Two such templates are expanded into normal form `num/den`
//! (polynomials over Q with checked i128 arithmetic) and compared by the polynomial identity `n1*d2 == n2*d1`.
//! `Some(true)` is a proof that they are the same rational function; `Some(false)` a proof that they differ. `decide` adds
//! the domain: every divisor met while evaluating gives a condition `p != 0`; equal functions with equal written conditions are
//! `Exact`, otherwise `Conditional` (equal wherever all conditions hold), contracts (`nonzero $k`) discharge conditions;
//! `None` = outside the fragment (functions, counts, comparisons, overflow), where only the pseudo-random agreement of
//! `formal::equivalent` remains, which is evidence and not a proof.

use crate::calc::Q;
use std::collections::{BTreeMap, HashMap};

type Mono = Vec<u32>;
#[derive(Clone, Debug, PartialEq)]
struct Poly(BTreeMap<Mono, Q>);

const ZERO: Q = Q { num: 0, den: 1 };
const ONE: Q = Q { num: 1, den: 1 };
const MAX_TERMS: usize = 4096;

impl Poly {
    fn c(q: Q) -> Poly { let mut m = BTreeMap::new(); if q.num != 0 { m.insert(vec![], q); } Poly(m) }
    fn var(k: usize) -> Poly { let mut e = vec![0; k + 1]; e[k] = 1; let mut m = BTreeMap::new(); m.insert(e, ONE); Poly(m) }
    fn norm(e: &Mono) -> Mono { let mut e = e.clone(); while e.last() == Some(&0) { e.pop(); } e }
    fn add(&self, o: &Poly) -> Option<Poly> {
        let mut m = self.0.clone();
        for (e, q) in &o.0 {
            let v = m.get(e).copied().unwrap_or(ZERO).add(*q)?;
            if v.num == 0 { m.remove(e); } else { m.insert(e.clone(), v); }
        }
        Some(Poly(m))
    }
    /// scaled so that the coefficient of the largest monomial is 1 (same zero set)
    fn monic(&self) -> Poly { let Some((_, &l)) = self.0.iter().next_back() else { return self.clone() }; match l.inv() { Some(il) => Poly(self.0.iter().filter_map(|(e, q)| Some((e.clone(), q.mul(il)?))).collect()), None => self.clone() } }
    fn vars(&self) -> Vec<usize> { let mut v: Vec<usize> = self.0.keys().flat_map(|e| e.iter().enumerate().filter(|(_, &x)| x > 0).map(|(i, _)| i)).collect(); v.sort(); v.dedup(); v }
    fn show(&self) -> String {
        let mut out = String::new();
        for (e, q) in self.0.iter().rev() {
            let mono: Vec<String> = e.iter().enumerate().filter(|(_, &x)| x > 0).map(|(i, &x)| if x == 1 { format!("${i}") } else { format!("${i}^{x}") }).collect();
            let neg = q.num < 0; let a = Q { num: q.num.abs(), den: q.den };
            let coef = if mono.is_empty() || a != ONE { a.to_string() } else { String::new() };
            let t = [coef, mono.join("*")].into_iter().filter(|x| !x.is_empty()).collect::<Vec<_>>().join("*");
            out += &if out.is_empty() { format!("{}{t}", if neg { "-" } else { "" }) } else { format!(" {} {t}", if neg { '-' } else { '+' }) };
        }
        if out.is_empty() { "0".into() } else { out }
    }
    fn neg(&self) -> Option<Poly> { Some(Poly(self.0.iter().map(|(e, q)| Some((e.clone(), q.neg()?))).collect::<Option<_>>()?)) }
    fn mul(&self, o: &Poly) -> Option<Poly> {
        let mut m: BTreeMap<Mono, Q> = BTreeMap::new();
        for (e1, q1) in &self.0 {
            for (e2, q2) in &o.0 {
                let n = e1.len().max(e2.len());
                let e = Poly::norm(&(0..n).map(|i| e1.get(i).unwrap_or(&0) + e2.get(i).unwrap_or(&0)).collect());
                let v = m.get(&e).copied().unwrap_or(ZERO).add(q1.mul(*q2)?)?;
                if v.num == 0 { m.remove(&e); } else { m.insert(e, v); }
            }
        }
        (m.len() <= MAX_TERMS).then_some(Poly(m))
    }
}

/// num / den
#[derive(Clone, Debug)]
struct Rat(Poly, Poly);

impl Rat {
    fn add(&self, o: &Rat) -> Option<Rat> { Some(Rat(self.0.mul(&o.1)?.add(&o.0.mul(&self.1)?)?, self.1.mul(&o.1)?)) }
    fn mul(&self, o: &Rat) -> Option<Rat> { Some(Rat(self.0.mul(&o.0)?, self.1.mul(&o.1)?)) }
    fn inv(&self) -> Option<Rat> { (!self.0 .0.is_empty()).then(|| Rat(self.1.clone(), self.0.clone())) }
    fn neg(&self) -> Option<Rat> { Some(Rat(self.0.neg()?, self.1.clone())) }
}

struct P<'a> { b: &'a [u8], i: usize, env: &'a HashMap<String, Rat>, conds: Vec<Poly> }

impl P<'_> {
    /// a divisor: the program is defined only where its numerator is not zero (a constant zero makes it undefined)
    fn cond(&mut self, n: &Poly) -> Option<()> {
        if n.0.is_empty() { return None; }
        if !(n.0.len() == 1 && n.0.contains_key(&vec![])) { let m = n.monic(); if !self.conds.contains(&m) { self.conds.push(m); } }
        Some(())
    }
    fn peek(&self) -> Option<u8> { self.b.get(self.i).copied() }
    fn expr(&mut self, d: u32) -> Option<Rat> {
        if d > 64 { return None; }
        let mut v = self.term(d)?;
        while let Some(c @ (b'+' | b'-')) = self.peek() { self.i += 1; let t = self.term(d)?; v = if c == b'+' { v.add(&t)? } else { v.add(&t.neg()?)? }; }
        Some(v)
    }
    fn term(&mut self, d: u32) -> Option<Rat> {
        let mut v = self.power(d)?;
        while let Some(c @ (b'*' | b'/')) = self.peek() {
            if c == b'*' && self.b.get(self.i + 1) == Some(&b'*') { break; }
            self.i += 1;
            let f = self.power(d)?;
            if c == b'/' { self.cond(&f.0)?; }
            v = if c == b'*' { v.mul(&f)? } else { v.mul(&f.inv()?)? };
        }
        Some(v)
    }
    fn power(&mut self, d: u32) -> Option<Rat> {
        let base = self.factor(d)?;
        let w = match (self.peek(), self.b.get(self.i + 1)) { (Some(b'^'), _) => 1, (Some(b'*'), Some(b'*')) => 2, _ => return Some(base) };
        self.i += w;
        let neg = self.peek() == Some(b'-');
        if neg { self.i += 1; }
        let s = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) { self.i += 1; }
        let e: u32 = std::str::from_utf8(&self.b[s..self.i]).ok()?.parse().ok()?;
        if e > 16 { return None; }
        let mut v = Rat(Poly::c(ONE), Poly::c(ONE));
        for _ in 0..e { v = v.mul(&base)?; }
        if neg { self.cond(&base.0)?; v.inv() } else { Some(v) }
    }
    fn factor(&mut self, d: u32) -> Option<Rat> {
        match self.peek()? {
            b'-' => { self.i += 1; self.factor(d + 1)?.neg() }
            b'(' => { self.i += 1; let v = self.expr(d + 1)?; (self.peek() == Some(b')')).then(|| self.i += 1)?; Some(v) }
            b'$' => {
                self.i += 1;
                let s = self.i;
                while self.peek().is_some_and(|c| c.is_ascii_digit()) { self.i += 1; }
                let k: usize = std::str::from_utf8(&self.b[s..self.i]).ok()?.parse().ok()?;
                (k < 64).then(|| Rat(Poly::var(k), Poly::c(ONE)))
            }
            c if c.is_ascii_lowercase() || c == b'_' => {
                let s = self.i;
                while self.peek().is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_') { self.i += 1; }
                if self.peek() == Some(b'(') { return None; } // a function: outside the fragment
                self.env.get(std::str::from_utf8(&self.b[s..self.i]).ok()?).cloned()
            }
            _ => {
                let s = self.i;
                while self.peek().is_some_and(|c| c.is_ascii_digit() || c == b'.') { self.i += 1; }
                Some(Rat(Poly::c(crate::calc::evaluate(std::str::from_utf8(&self.b[s..self.i]).ok()?)?), Poly::c(ONE)))
            }
        }
    }
}

/// Normal form of the template's `answer` (None outside the fragment).
fn rat(tpl: &str) -> Option<Rat> { rat_dom(tpl).map(|x| x.0) }

/// Normal form plus the domain conditions: every divisor numerator met while evaluating the template must be non-zero.
fn rat_dom(tpl: &str) -> Option<(Rat, Vec<Poly>)> {
    let mut env: HashMap<String, Rat> = HashMap::new(); let mut conds: Vec<Poly> = Vec::new();
    for st in tpl.split([';', '\n']).map(str::trim).filter(|s| !s.is_empty()) {
        let (name, e) = st.split_once('=')?;
        let (name, e) = (name.trim(), e.trim());
        if e.starts_with('=') || !name.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_') { return None; }
        let src: Vec<u8> = e.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
        let mut p = P { b: &src, i: 0, env: &env, conds: std::mem::take(&mut conds) };
        let v = p.expr(0)?;
        if p.i != src.len() { return None; }
        conds = p.conds;
        env.insert(name.to_string(), v);
    }
    Some((env.remove("answer")?, conds))
}

/// Three kinds of result, kept apart (TC-007F item 2). Only `Exact` and `Conditional` are proofs; agreement at sample
/// points (`formal::equivalent`) is never turned into either.
#[derive(Clone, Debug, PartialEq)]
pub enum Equiv {
    /// identical rational functions with the same written domain conditions
    Exact,
    /// identical rational functions; equal wherever every listed condition holds. `only_a`/`only_b`: conditions written by one
    /// side only (a singularity that simplification removed or introduced); `domain_only`: slots the value does not depend on
    Conditional { conditions: Vec<String>, only_a: Vec<String>, only_b: Vec<String>, domain_only: Vec<usize> },
    /// different rational functions: they differ on a dense subset of the common domain (proof)
    Different,
    /// outside the rational fragment
    Unknown,
}

/// Decide equivalence with domains. `nonzero`: slots a contract guarantees to be non-zero; a condition that is exactly
/// such a slot (up to a constant factor) is discharged.
pub fn decide(t1: &str, t2: &str, nonzero: &[usize]) -> Equiv {
    let (Some((a, ca)), Some((b, cb))) = (rat_dom(t1), rat_dom(t2)) else { return Equiv::Unknown };
    if a.1 .0.is_empty() || b.1 .0.is_empty() { return Equiv::Unknown; }
    let (Some(l), Some(r)) = (a.0.mul(&b.1), b.0.mul(&a.1)) else { return Equiv::Unknown };
    if l != r { return Equiv::Different; }
    let discharged = |c: &Poly| nonzero.iter().any(|&k| *c == Poly::var(k));
    let ca: Vec<Poly> = ca.into_iter().filter(|c| !discharged(c)).collect();
    let cb: Vec<Poly> = cb.into_iter().filter(|c| !discharged(c)).collect();
    let only_a: Vec<String> = ca.iter().filter(|c| !cb.contains(c)).map(|c| format!("{} != 0", c.show())).collect();
    let only_b: Vec<String> = cb.iter().filter(|c| !ca.contains(c)).map(|c| format!("{} != 0", c.show())).collect();
    // same written conditions: the domains are equal, so the functions are equal on all of it
    if only_a.is_empty() && only_b.is_empty() { return Equiv::Exact; }
    let mut all: Vec<String> = ca.iter().chain(cb.iter().filter(|c| !ca.contains(c))).map(|c| format!("{} != 0", c.show())).collect(); all.dedup();
    let mut dvars: Vec<usize> = ca.iter().chain(&cb).flat_map(|c| c.vars()).collect(); dvars.sort(); dvars.dedup();
    // a slot that cancels from the normal form can still restrict the domain
    let nf = normal_vars(&a);
    Equiv::Conditional { conditions: all, only_a, only_b, domain_only: dvars.into_iter().filter(|v| !nf.contains(v)).collect() }
}

/// Slots the rational function really depends on: a slot whose substitution by two different constants leaves
/// num*den' = num'*den unchanged is not a dependency. Checked exactly with the constants 2 and 3.
fn normal_vars(a: &Rat) -> Vec<usize> {
    let mut vs = a.0.vars(); vs.extend(a.1.vars()); vs.sort(); vs.dedup();
    vs.into_iter().filter(|&k| {
        let at = |p: &Poly, c: i128| -> Option<Poly> { let mut r = Poly(BTreeMap::new()); for (e, q) in &p.0 { let x = e.get(k).copied().unwrap_or(0); let mut e2 = e.clone(); if k < e2.len() { e2[k] = 0; } let e2 = Poly::norm(&e2); let f = (0..x).try_fold(ONE, |acc, _| acc.mul(Q { num: c, den: 1 }))?; r = r.add(&Poly(BTreeMap::from([(e2, q.mul(f)?)])))?; } Some(r) };
        match (at(&a.0, 2), at(&a.1, 2), at(&a.0, 3), at(&a.1, 3)) {
            (Some(n2), Some(d2), Some(n3), Some(d3)) => match (n2.mul(&d3), n3.mul(&d2)) { (Some(x), Some(y)) => x != y, _ => true },
            _ => true,
        }
    }).collect()
}

/// Exact decision in the rational fragment: Some(true) proved identical rational functions, Some(false) proved different.
/// Same rational function (ignoring domains; see `decide` for the domain-aware verdict).
pub fn same(t1: &str, t2: &str) -> Option<bool> {
    let (a, b) = (rat(t1)?, rat(t2)?);
    if a.1 .0.is_empty() || b.1 .0.is_empty() { return None; }
    Some(a.0.mul(&b.1)? == b.0.mul(&a.1)?)
}

#[cfg(test)]
mod tests {
    use super::{decide, same, Equiv};

    #[test]
    fn decides_the_rational_fragment_exactly() {
        assert_eq!(same("x = $0; y = $1; answer = x*y + x", "answer = $0*($1+1)"), Some(true));
        assert_eq!(same("answer = ($0 + $1) / 2", "answer = $0/2 + $1/2"), Some(true));
        assert_eq!(same("answer = $0 / 100 * $1", "answer = $1 * $0 / 100"), Some(true));
        assert_eq!(same("answer = ($0^2 - $1^2) / ($0 - $1)", "answer = $0 + $1"), Some(true));
        assert_eq!(same("answer = $0*($1+1)", "answer = $1*($0+1)"), Some(false));
        assert_eq!(same("answer = 0.25 * $0", "answer = $0 / 4"), Some(true));
        assert_eq!(same("answer = primes($0, $1)", "answer = primes($0, $1)"), None);
    }

    #[test]
    fn keeps_domains_and_conditions_apart() {
        assert_eq!(decide("answer = $0 * ($1 + 1)", "answer = $0*$1 + $0", &[]), Equiv::Exact);
        assert_eq!(decide("answer = $0 / $1", "a = 1 / $1; answer = $0 * a", &[]), Equiv::Exact);
        // simplification removes the singularity $0 = $1
        match decide("answer = ($0^2 - $1^2) / ($0 - $1)", "answer = $0 + $1", &[]) {
            Equiv::Conditional { only_a, only_b, .. } => { assert_eq!(only_a, vec!["$0 - $1 != 0".to_string()]); assert!(only_b.is_empty()); }
            e => panic!("{e:?}"),
        }
        // x * y / y = x except at y = 0; slot 1 only restricts the domain
        match decide("answer = $0 * $1 / $1", "answer = $0", &[]) {
            Equiv::Conditional { domain_only, .. } => assert_eq!(domain_only, vec![1]),
            e => panic!("{e:?}"),
        }
        // a contract "nonzero $1" discharges the condition
        assert_eq!(decide("answer = $0 * $1 / $1", "answer = $0", &[1]), Equiv::Exact);
        assert_eq!(decide("answer = $0 / $1", "answer = $1 / $0", &[]), Equiv::Different);
        assert_eq!(decide("answer = $0 / 0", "answer = $0", &[]), Equiv::Unknown);
        assert_eq!(decide("answer = sqrt($0)", "answer = sqrt($0)", &[]), Equiv::Unknown);
    }
}
