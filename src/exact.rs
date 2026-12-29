//! Exact equivalence of two templates in the rational-arithmetic fragment (TC-007 item 6).
//!
//! A template whose statements use only numbers, slots `$k`, earlier bindings, `+ - * /`, parentheses and integer
//! powers denotes a rational function of the slots. Two such templates are expanded into normal form `num/den`
//! (polynomials over Q with checked i128 arithmetic) and compared by the polynomial identity `n1*d2 == n2*d1`.
//! `Some(true)` is a proof that they are the same rational function; `Some(false)` a proof that they differ;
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

struct P<'a> { b: &'a [u8], i: usize, env: &'a HashMap<String, Rat> }

impl P<'_> {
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
        if neg { v.inv() } else { Some(v) }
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
fn rat(tpl: &str) -> Option<Rat> {
    let mut env: HashMap<String, Rat> = HashMap::new();
    for st in tpl.split([';', '\n']).map(str::trim).filter(|s| !s.is_empty()) {
        let (name, e) = st.split_once('=')?;
        let (name, e) = (name.trim(), e.trim());
        if e.starts_with('=') || !name.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_') { return None; }
        let src: Vec<u8> = e.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
        let mut p = P { b: &src, i: 0, env: &env };
        let v = p.expr(0)?;
        if p.i != src.len() { return None; }
        env.insert(name.to_string(), v);
    }
    env.remove("answer")
}

/// Exact decision in the rational fragment: Some(true) proved identical rational functions, Some(false) proved different.
pub fn same(t1: &str, t2: &str) -> Option<bool> {
    let (a, b) = (rat(t1)?, rat(t2)?);
    if a.1 .0.is_empty() || b.1 .0.is_empty() { return None; }
    Some(a.0.mul(&b.1)? == b.0.mul(&a.1)?)
}

#[cfg(test)]
mod tests {
    use super::same;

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
}
