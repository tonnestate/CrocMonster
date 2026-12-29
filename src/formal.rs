//! CrocFormal: a multistage formal representation of a task, written by a
//! model (or taken from a stored template) and evaluated exactly.
//!
//! Program: statements separated by `;` or newlines, each `name = expr`;
//! `answer` is the result. `expr` is exact rational arithmetic over earlier
//! names (`calc`) or a count `count[a,b,c]{one(a,b) or(a,!c) xor(b,c)=1}`
//! (number of satisfying assignments, `constraint::Instance::count`).
//!
//! Before execution, bindings that `answer` does not depend on are removed
//! (they are never computed). Two checks relate the program to its text:
//! `coverage` (every number of the text is used) and templates: the
//! numbers of the text become slots, so a program is a reusable capability
//! for every text with the same skeleton.

use crate::calc::{evaluate_with, Q};
use crate::constraint::{Constraint, Instance};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    pub stmts: Vec<(String, String)>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Work {
    pub bindings: usize,
    pub evaluated: usize,
    pub counts: usize,
}

fn is_name(s: &str) -> bool {
    let mut c = s.bytes();
    matches!(c.next(), Some(b'a'..=b'z' | b'_')) && c.all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

/// Splits at top-level `;` and newlines (not inside brackets).
fn split_top(s: &str) -> Vec<String> {
    let (mut out, mut cur, mut depth) = (Vec::new(), String::new(), 0i32);
    for ch in s.chars() {
        match ch {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            _ => {}
        }
        if depth == 0 && (ch == ';' || ch == '\n') {
            out.push(std::mem::take(&mut cur));
        } else {
            cur.push(ch);
        }
    }
    out.push(cur);
    out.into_iter().map(|t| t.trim().to_string()).filter(|t| !t.is_empty()).collect()
}

/// Splits at top-level `=` (not `==`, not inside brackets).
fn split_assign(s: &str) -> Vec<String> {
    let (mut out, mut cur, mut depth) = (Vec::new(), String::new(), 0i32);
    let c: Vec<char> = s.chars().collect();
    for (i, &ch) in c.iter().enumerate() {
        match ch {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            _ => {}
        }
        let eq = ch == '=' && c.get(i + 1) != Some(&'=') && (i == 0 || c[i - 1] != '=');
        if depth == 0 && eq {
            out.push(std::mem::take(&mut cur));
        } else {
            cur.push(ch);
        }
    }
    out.push(cur);
    out
}

impl Program {
    pub fn parse(text: &str) -> Option<Self> {
        let t = text.replace(['`', '\u{2212}'], " ").replace('×', "*").replace('·', "*").replace(':', "/");
        let mut stmts = Vec::new();
        for s in split_top(&t) {
            let parts = split_assign(&s);
            let (e, names) = parts.split_last()?;
            if names.is_empty() {
                return None;
            }
            let names: Vec<String> = names.iter().map(|n| n.trim().to_lowercase()).collect();
            if names.iter().any(|n| !is_name(n)) {
                return None;
            }
            // `a = b = e` binds b = e, then a = b
            let last = names.last()?.clone();
            stmts.push((last.clone(), e.trim().to_lowercase()));
            for n in names.iter().rev().skip(1) {
                stmts.push((n.clone(), last.clone()));
            }
        }
        (stmts.iter().any(|s| s.0 == "answer")).then_some(Program { stmts })
    }

    /// Names an expression refers to (outside count brackets).
    fn refs(e: &str) -> Vec<String> {
        let mut out = Vec::new();
        let b = e.as_bytes();
        let (mut i, mut depth) = (0, 0);
        while i < b.len() {
            match b[i] {
                b'[' | b'{' => depth += 1,
                b']' | b'}' => depth -= 1,
                c if depth == 0 && (c.is_ascii_lowercase() || c == b'_') && (i == 0 || !b[i - 1].is_ascii_alphanumeric()) => {
                    let s = i;
                    while i < b.len() && (b[i].is_ascii_lowercase() || b[i].is_ascii_digit() || b[i] == b'_') {
                        i += 1;
                    }
                    let w = &e[s..i];
                    // `count[` is the primitive; a binding that is merely named count is an ordinary reference
                    if w != "count" || !e[i..].trim_start().starts_with('[') {
                        out.push(w.to_string());
                    }
                    continue;
                }
                _ => {}
            }
            i += 1;
        }
        out
    }

    /// Bindings `answer` depends on (last definition of a name wins).
    pub fn live(&self) -> HashSet<usize> {
        let mut def: HashMap<&str, usize> = HashMap::new();
        let mut deps: Vec<Vec<usize>> = Vec::new();
        for (k, (n, e)) in self.stmts.iter().enumerate() {
            let own = e.trim_start().starts_with("solve(");
            deps.push(Self::refs(e).iter().filter(|r| !(own && *r == n)).filter_map(|r| def.get(r.as_str()).copied()).collect());
            def.insert(n, k);
        }
        let mut live = HashSet::new();
        let mut stack: Vec<usize> = def.get("answer").copied().into_iter().collect();
        while let Some(k) = stack.pop() {
            if live.insert(k) {
                stack.extend(deps[k].iter().copied());
            }
        }
        live
    }

    pub fn eval(&self) -> Option<(Q, Work)> {
        let live = self.live();
        let mut env: HashMap<String, Q> = HashMap::new();
        let mut w = Work { bindings: self.stmts.len(), ..Work::default() };
        let mut last = None;
        for (k, (n, e)) in self.stmts.iter().enumerate() {
            if !live.contains(&k) {
                continue;
            }
            let v = if let Some(rest) = count_body(e) {
                w.counts += 1;
                count(&inline_conditions(rest, &self.stmts[..k]))?
            } else if let Some(eq) = e.trim().strip_prefix("solve(").and_then(|r| r.strip_suffix(')')) {
                solve(n, eq, &env)?
            } else {
                let lookup = |x: &str| env.get(x).copied();
                evaluate_with(e, &lookup)?
            };
            w.evaluated += 1;
            env.insert(n.clone(), v);
            if n == "answer" {
                last = Some(v);
            }
        }
        last.map(|v| (v, w))
    }

    pub fn show(&self) -> String {
        self.stmts.iter().map(|(n, e)| format!("{n} = {e}")).collect::<Vec<_>>().join("; ")
    }
}

/// `[a,b,c]{one(a,b) or(a,!c) xor(b,c)=1}` -> number of satisfying assignments.
/// Boolean formula of a count body.
#[derive(Clone, Debug)]
enum B {
    Var(u32),
    Not(Box<B>),
    And(Vec<B>),
    Or(Vec<B>),
    Xor(Vec<B>),
    One(Vec<B>),
    Const(bool),
}

impl B {
    fn eval(&self, x: &[bool]) -> bool {
        match self {
            B::Var(v) => x[*v as usize],
            B::Not(b) => !b.eval(x),
            B::And(v) => v.iter().all(|b| b.eval(x)),
            B::Or(v) => v.iter().any(|b| b.eval(x)),
            B::Xor(v) => v.iter().fold(false, |a, b| a ^ b.eval(x)),
            B::One(v) => v.iter().filter(|b| b.eval(x)).count() == 1,
            B::Const(c) => *c,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Name(String),
    Open,
    Close,
    Comma,
    Not,
    And,
    Or,
    Xor,
    Eq(bool),
    Lit(bool),
}

fn tokens(s: &str) -> Option<Vec<Tok>> {
    let c: Vec<char> = s.chars().collect();
    let (mut out, mut i) = (Vec::new(), 0);
    while i < c.len() {
        let ch = c[i];
        i += 1;
        out.push(match ch {
            ' ' | '\t' | '\n' | '\r' | ';' | '.' => continue,
            '(' | '[' => Tok::Open,
            ')' | ']' => Tok::Close,
            ',' => Tok::Comma,
            '!' | '¬' | '~' => Tok::Not,
            '&' | '∧' => {
                if c.get(i) == Some(&'&') { i += 1 }
                Tok::And
            }
            '|' | '∨' => {
                if c.get(i) == Some(&'|') { i += 1 }
                Tok::Or
            }
            '^' | '⊕' => Tok::Xor,
            '=' => {
                if c.get(i) == Some(&'=') { i += 1 }
                let b = match c.get(i) { Some('1') => true, Some('0') => false, _ => return None };
                i += 1;
                Tok::Eq(b)
            }
            '0' | '1' => Tok::Lit(ch == '1'),
            ch if ch.is_ascii_lowercase() || ch == '_' => {
                let s = i - 1;
                while i < c.len() && (c[i].is_ascii_lowercase() || c[i].is_ascii_digit() || c[i] == '_') {
                    i += 1;
                }
                match c[s..i].iter().collect::<String>().as_str() {
                    "and" => Tok::And,
                    "or" if c.get(i) != Some(&'(') && c.get(i) != Some(&'[') => Tok::Or,
                    "xor" if c.get(i) != Some(&'(') && c.get(i) != Some(&'[') => Tok::Xor,
                    "not" => Tok::Not,
                    w => Tok::Name(w.to_string()),
                }
            }
            _ => return None,
        });
    }
    Some(out)
}

struct P<'a> {
    t: Vec<Tok>,
    i: usize,
    var: &'a dyn Fn(&str) -> Option<u32>,
}

impl P<'_> {
    fn peek(&self) -> Option<&Tok> {
        self.t.get(self.i)
    }
    fn eat(&mut self, t: &Tok) -> bool {
        let hit = self.peek() == Some(t);
        self.i += hit as usize;
        hit
    }
    fn or(&mut self) -> Option<B> {
        let mut v = vec![self.and()?];
        while self.eat(&Tok::Or) {
            v.push(self.and()?);
        }
        Some(if v.len() == 1 { v.pop()? } else { B::Or(v) })
    }
    // juxtaposition is conjunction (old syntax: `or(a,b) one(c,d)`)
    fn and(&mut self) -> Option<B> {
        let mut v = vec![self.xor()?];
        loop {
            if self.eat(&Tok::And) || matches!(self.peek(), Some(Tok::Name(_) | Tok::Open | Tok::Not | Tok::Lit(_))) {
                v.push(self.xor()?);
            } else {
                break;
            }
        }
        Some(if v.len() == 1 { v.pop()? } else { B::And(v) })
    }
    fn xor(&mut self) -> Option<B> {
        let mut v = vec![self.unary()?];
        while self.eat(&Tok::Xor) {
            v.push(self.unary()?);
        }
        Some(if v.len() == 1 { v.pop()? } else { B::Xor(v) })
    }
    fn unary(&mut self) -> Option<B> {
        if self.eat(&Tok::Not) {
            return Some(B::Not(Box::new(self.unary()?)));
        }
        let b = self.primary()?;
        Some(match self.peek() {
            Some(&Tok::Eq(p)) => {
                self.i += 1;
                if p { b } else { B::Not(Box::new(b)) }
            }
            _ => b,
        })
    }
    fn primary(&mut self) -> Option<B> {
        match self.peek()?.clone() {
            Tok::Open => {
                self.i += 1;
                let b = self.or()?;
                self.eat(&Tok::Close).then_some(b)
            }
            Tok::Lit(c) => {
                self.i += 1;
                Some(B::Const(c))
            }
            Tok::Name(w) => {
                self.i += 1;
                if !matches!(w.as_str(), "one" | "or" | "and" | "xor") || !self.eat(&Tok::Open) {
                    return (self.var)(&w).map(B::Var);
                }
                let mut args = vec![self.or()?];
                while self.eat(&Tok::Comma) {
                    args.push(self.or()?);
                }
                if !self.eat(&Tok::Close) {
                    return None;
                }
                Some(match w.as_str() {
                    "one" => B::One(args),
                    "or" => B::Or(args),
                    "and" => B::And(args),
                    _ => B::Xor(args),
                })
            }
            _ => None,
        }
    }
}

fn lit(b: &B) -> Option<(u32, bool)> {
    match b {
        B::Var(v) => Some((*v, true)),
        B::Not(x) => match **x {
            B::Var(v) => Some((v, false)),
            _ => None,
        },
        _ => None,
    }
}

fn vars(v: &[B]) -> Option<Vec<u32>> {
    v.iter().map(|b| if let B::Var(x) = b { Some(*x) } else { None }).collect()
}

/// A conjunct as a constraint, if it has one of the three native forms.
fn native(b: &B) -> Option<Option<Constraint>> {
    Some(Some(match b {
        B::Const(true) => return Some(None),
        B::One(v) => Constraint::ExactOne(vars(v)?),
        B::Xor(v) => Constraint::Xor(vars(v)?, true),
        B::Not(x) if matches!(**x, B::Xor(_)) => {
            let B::Xor(v) = &**x else { unreachable!() };
            Constraint::Xor(vars(v)?, false)
        }
        B::Or(v) => Constraint::Clause(v.iter().map(lit).collect::<Option<_>>()?),
        b => Constraint::Clause(vec![lit(b)?]),
    }))
}

/// Conditions named before the count (`b1 = or(b,d)`, then `count[..]{b1 and ..}`) are inlined into
/// the count body; names that are count variables are left alone. Three rounds cover nested names.
pub(crate) fn inline_conditions(rest: &str, before: &[(String, String)]) -> String {
    let Some((vars_, body)) = rest.trim().strip_prefix('[').and_then(|r| r.split_once(']')) else { return rest.to_string() };
    let vars: Vec<&str> = vars_.split(',').map(str::trim).collect();
    let mut body = body.to_string();
    for _ in 0..3 {
        let mut out = String::new();
        let mut word = String::new();
        for ch in body.chars().chain(std::iter::once(' ')) {
            if ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '_' {
                word.push(ch);
                continue;
            }
            match before.iter().rev().find(|(n, _)| *n == word) {
                Some((_, e)) if !vars.contains(&word.as_str()) && !word.starts_with(|c: char| c.is_ascii_digit()) => out += &format!("({e})"),
                _ => out += &word,
            }
            word.clear();
            out.push(ch);
        }
        out.pop();
        body = out;
    }
    format!("[{vars_}]{body}")
}

/// `x = solve(lhs == rhs)`: the binding's own name is the unknown. The equation is solved exactly when
/// lhs - rhs is affine in x or in 1/x (checked at four points); the root is verified by substitution.
fn solve(x: &str, eq: &str, env: &HashMap<String, Q>) -> Option<Q> {
    let (l, r) = eq.split_once("==").or_else(|| eq.split_once('='))?;
    let f = |v: Q| -> Option<Q> {
        let look = |n: &str| if n == x { Some(v) } else { env.get(n).copied() };
        evaluate_with(l, &look)?.add(evaluate_with(r, &look)?.neg()?)
    };
    let q = |n: i128| Q { num: n, den: 1 };
    for inverse in [false, true] {
        let at = |t: Q| if inverse { t.inv().and_then(|y| f(y)) } else { f(t) };
        let pts: Option<Vec<Q>> = (1..=4).map(|t| at(q(t))).collect();
        let Some(p) = pts else { continue };
        let d = p[1].add(p[0].neg()?)?;
        if d.num == 0 || (1..3).any(|k| p[k].neg().and_then(|m| p[k + 1].add(m)) != Some(d)) {
            continue;
        }
        // affine in t: p(t) = p(1) + (t-1) d = 0
        let t = q(1).add(p[0].mul(d.inv()?)?.neg()?)?;
        let root = if inverse { t.inv()? } else { t };
        if f(root)?.num == 0 {
            return Some(root);
        }
    }
    None
}

pub(crate) fn count(s: &str) -> Option<Q> {
    let s = s.trim();
    let (vars_, rest) = s.strip_prefix('[')?.split_once(']')?;
    let names: Vec<String> = vars_.split(',').map(|v| v.trim().to_string()).filter(|v| !v.is_empty()).collect();
    if names.is_empty() || names.len() > 64 || names.iter().any(|n| !is_name(n)) {
        return None;
    }
    let var = |t: &str| names.iter().position(|n| n == t).map(|p| p as u32);
    let body = rest.trim().strip_prefix('{')?.strip_suffix('}')?;
    let mut p = P { t: tokens(body)?, i: 0, var: &var };
    let f = p.or()?;
    if p.i != p.t.len() {
        return None;
    }
    let conj = match f {
        B::And(v) => v,
        b => vec![b],
    };
    let n = names.len() as u32;
    let native: Option<Vec<Option<Constraint>>> = conj.iter().map(native).collect();
    let c = match native {
        Some(cs) => crate::select::count(&Instance { vars: n, constraints: cs.into_iter().flatten().collect() }).0,
        // general formula: exhaustive, bounded
        None if n <= 24 => (0u64..1 << n)
            .filter(|b| {
                let x: Vec<bool> = (0..n).map(|i| b >> i & 1 == 1).collect();
                conj.iter().all(|c| c.eval(&x))
            })
            .count() as u128,
        None => return None,
    };
    Some(Q { num: i128::try_from(c).ok()?, den: 1 })
}

/// Numbers of a text, in order (decimal comma or point).
/// The bracket part of a count primitive `count[..]{..}`; None for any other expression (also for a name `count`).
pub(crate) fn count_body(e: &str) -> Option<&str> {
    e.trim().strip_prefix("count").filter(|r| r.trim_start().starts_with('['))
}

/// Repairs a program whose only defect is misspelt names: every used but undefined name (length >= 4) is renamed to
/// the unique defined name within edit distance 2. None if nothing to repair or any undefined name stays ambiguous.
/// A repaired program is still only a proposal; it must pass the dual check like any other (Q13-15).
pub fn repair_names(src: &str) -> Option<String> {
    const KEYS: [&str; 10] = ["answer", "count", "solve", "one", "or", "and", "xor", "not", "true", "false"];
    let ident = |s: &str| -> Vec<(usize, usize)> {
        let b = s.as_bytes();
        let mut v = Vec::new();
        let mut i = 0;
        while i < b.len() {
            if b[i].is_ascii_alphabetic() || b[i] == b'_' {
                let j = (i..b.len()).find(|&j| !(b[j].is_ascii_alphanumeric() || b[j] == b'_')).unwrap_or(b.len());
                v.push((i, j));
                i = j;
            } else { i += 1 }
        }
        v
    };
    let defined: Vec<&str> = src.split(|c| c == ';' || c == '\n')
        .filter_map(|st| st.split_once('=').map(|(l, _)| l.trim()))
        .filter(|l| !l.is_empty() && l.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))
        .collect();
    let dist = |a: &str, b: &str| {
        let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
        let mut d: Vec<usize> = (0..=b.len()).collect();
        for i in 1..=a.len() {
            let mut prev = d[0];
            d[0] = i;
            for j in 1..=b.len() {
                let t = d[j];
                d[j] = (d[j] + 1).min(d[j - 1] + 1).min(prev + (a[i - 1] != b[j - 1]) as usize);
                prev = t;
            }
        }
        d[b.len()]
    };
    let mut out = String::new();
    let (mut last, mut changed) = (0, false);
    for (i, j) in ident(src) {
        let w = &src[i..j];
        if w.len() < 4 || KEYS.contains(&w) || defined.contains(&w) { continue; }
        let near: Vec<&&str> = defined.iter().filter(|d| dist(w, d) <= 2).collect();
        let [to] = near[..] else { return None };
        out.push_str(&src[last..i]);
        out.push_str(to);
        last = j;
        changed = true;
    }
    out.push_str(&src[last..]);
    changed.then_some(out)
}

/// Byte spans of the number tokens of a text: digits with inner '.'/',' before a digit, and a leading point ".75" (= 0.75)
/// when the point does not follow a letter, digit or '_'. The single tokenizer for numbers, percent flags, units and bw.
pub fn number_spans(text: &str) -> Vec<(usize, usize)> {
    let b = text.as_bytes();
    let (mut out, mut i) = (Vec::new(), 0);
    let word = |j: usize| j > 0 && (b[j - 1].is_ascii_alphanumeric() || b[j - 1] == b'_');
    while i < b.len() {
        let lead = b[i] == b'.' && i + 1 < b.len() && b[i + 1].is_ascii_digit() && !word(i);
        if (b[i].is_ascii_digit() && !word(i)) || lead {
            let s = i;
            i += lead as usize;
            while i < b.len() && (b[i].is_ascii_digit() || ((b[i] == b',' || b[i] == b'.') && i + 1 < b.len() && b[i + 1].is_ascii_digit())) {
                i += 1;
            }
            out.push((s, i));
        } else {
            i += 1;
        }
    }
    out
}

pub fn numbers(text: &str) -> Vec<Q> {
    number_spans(text).into_iter().filter_map(|(s, e)| crate::calc::evaluate(&text[s..e])).collect()
}

/// For each number of `numbers(text)`: is it a percentage ("Prozent", "percent", "%" follows)?
pub fn percent_flags(text: &str) -> Vec<bool> {
    number_spans(text)
        .into_iter()
        .filter(|&(s, e)| crate::calc::evaluate(&text[s..e]).is_some())
        .map(|(_, e)| {
            let rest = text[e..].trim_start().to_lowercase();
            rest.starts_with("prozent") || rest.starts_with("percent") || rest.starts_with('%')
        })
        .collect()
}

/// Ways a program may write text number q: q itself and, for a percentage, q/100, 1+q/100,
/// 1-q/100 (rate, growth factor, discount factor). Pairs (value, template with `$j`).
fn aliases(q: Q, percent: bool, j: usize) -> Vec<(Q, String)> {
    let mut v = vec![(q, format!("${j}"))];
    if percent {
        let (a, b) = (q.num, q.den);
        for (e, tpl) in [(format!("{a}/{b}/100"), format!("(${j}/100)")), (format!("1+{a}/{b}/100"), format!("(1+${j}/100)")), (format!("1-{a}/{b}/100"), format!("(1-${j}/100)"))] {
            if let Some(r) = crate::calc::evaluate(&e) {
                v.push((r, tpl));
            }
        }
    }
    v
}

fn literals(p: &Program) -> Vec<Q> {
    let live = p.live();
    p.stmts
        .iter()
        .enumerate()
        .filter(|(k, (_, e))| live.contains(k) && count_body(e).is_none())
        .flat_map(|(_, (_, e))| numbers(e))
        .collect()
}

/// Numbers of the text that no live arithmetic statement uses (count
/// bodies carry no numbers). Empty = covered.
pub fn coverage(text: &str, p: &Program) -> Vec<Q> {
    let used = literals(p);
    let pct = percent_flags(text);
    numbers(text)
        .into_iter()
        .enumerate()
        .filter(|&(j, q)| !aliases(q, pct[j], j).iter().any(|(a, _)| used.contains(a)))
        .map(|(_, q)| q)
        .collect()
}

/// The text with every number replaced by `#`.
pub fn skeleton(text: &str) -> String {
    let mut out = String::new();
    let b = text.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i].is_ascii_digit() && (i == 0 || !b[i - 1].is_ascii_alphanumeric()) {
            while i < b.len() && (b[i].is_ascii_digit() || ((b[i] == b',' || b[i] == b'.') && i + 1 < b.len() && b[i + 1].is_ascii_digit())) {
                i += 1;
            }
            out.push('#');
        } else {
            let ch = text[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Template: the program with every literal equal to the k-th text number
/// written as `$k`, and binding names canonical (`v0, v1, …`, `answer`).
/// None if a used text number occurs twice in the text (ambiguous slot).
pub fn template(text: &str, p: &Program) -> Option<String> {
    let nums = numbers(text);
    let pct = percent_flags(text);
    let live = p.live();
    let mut rename: HashMap<String, String> = HashMap::new();
    let mut out = Vec::new();
    for (k, (n, e)) in p.stmts.iter().enumerate() {
        if !live.contains(&k) {
            continue;
        }
        if e.trim_start().starts_with("solve(") && n != "answer" {
            rename.insert(n.clone(), format!("v{}", rename.len()));
        }
        let mut t = String::new();
        let b = e.as_bytes();
        let mut i = 0;
        while i < b.len() {
            let c = b[i];
            if c.is_ascii_digit() && (i == 0 || !b[i - 1].is_ascii_alphanumeric()) && !e[..i].contains('{') {
                let s = i;
                while i < b.len() && (b[i].is_ascii_digit() || (b[i] == b'.' && i + 1 < b.len() && b[i + 1].is_ascii_digit())) {
                    i += 1;
                }
                let q = crate::calc::evaluate(&e[s..i])?;
                let hits: Vec<String> = nums
                    .iter()
                    .enumerate()
                    .flat_map(|(j, &x)| aliases(x, pct[j], j))
                    .filter(|(a, _)| *a == q)
                    .map(|(_, tpl)| tpl)
                    .collect();
                match hits.as_slice() {
                    [h] => t.push_str(h),
                    [] => t.push_str(&e[s..i]),
                    _ => return None,
                }
                continue;
            }
            if (c.is_ascii_lowercase() || c == b'_') && (i == 0 || !b[i - 1].is_ascii_alphanumeric()) && !e[..i].contains('[') {
                let s = i;
                while i < b.len() && (b[i].is_ascii_lowercase() || b[i].is_ascii_digit() || b[i] == b'_') {
                    i += 1;
                }
                let w = &e[s..i];
                t.push_str(rename.get(w).map(String::as_str).unwrap_or(w));
                continue;
            }
            if !c.is_ascii_whitespace() {
                t.push(c as char);
            } else if e[..i].contains('[') && !t.ends_with(' ') {
                t.push(' '); // count bodies separate words by spaces (`b or d`)
            }
            i += 1;
        }
        let canon = match rename.get(n.as_str()) {
            Some(c) if e.trim_start().starts_with("solve(") => c.clone(),
            _ => if n == "answer" { "answer".to_string() } else { format!("v{}", rename.len()) },
        };
        rename.insert(n.clone(), canon.clone());
        out.push(format!("{canon}={t}"));
    }
    Some(out.join(";"))
}

/// Instantiates a template with the numbers of a text of the same skeleton.
pub fn instantiate(tpl: &str, text: &str) -> Option<Program> {
    instantiate_with(tpl, &numbers(text))
}

pub fn instantiate_with(tpl: &str, nums: &[Q]) -> Option<Program> {
    let mut s = String::new();
    let mut it = tpl.chars().peekable();
    while let Some(c) = it.next() {
        if c == '$' {
            let mut d = String::new();
            while it.peek().is_some_and(|x| x.is_ascii_digit()) {
                d.push(it.next().unwrap());
            }
            let q = nums.get(d.parse::<usize>().ok()?)?;
            s.push_str(&format!("({}/{})", q.num, q.den));
        } else {
            s.push(c);
        }
    }
    Program::parse(&s)
}

/// Agreement of two templates over `slots` numbers at `trials` fixed pseudo-random points.
/// EVIDENCE, NOT A PROOF of equivalence: the Schwartz-Zippel bound holds only for rational functions
/// of bounded degree, and templates may contain counts, primes, comparisons or loops; the points are
/// deterministic. Callers use it as an acceptance test next to independent checks (units, guards,
/// SQL/calculator agreement), never as a certificate. Points where either side is undefined are
/// skipped; fewer than `trials` defined points = not shown.
pub fn equivalent(t1: &str, t2: &str, slots: usize, trials: usize) -> bool {
    let mut x: u64 = 0x9e3779b97f4a7c15;
    let (mut agree, mut tries) = (0, 0);
    while agree < trials && tries < 4 * trials {
        tries += 1;
        let pt: Vec<Q> = (0..slots)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                Q { num: (x % 1_000_003) as i128 + 1, den: 1 }
            })
            .collect();
        let v = |t: &str| instantiate_with(t, &pt).and_then(|p| p.eval()).map(|r| r.0);
        match (v(t1), v(t2)) {
            (Some(a), Some(b)) if a == b => agree += 1,
            (Some(_), Some(_)) => return false,
            _ => {}
        }
    }
    agree == trials
}

#[cfg(test)]
mod tests {
    use super::*;

    const T1: &str = "Ein Mantel kostet 120 Euro und wird um 25 % reduziert, danach kommen 5 Euro Versand dazu.";
    const T2: &str = "Ein Mantel kostet 80 Euro und wird um 10 % reduziert, danach kommen 7 Euro Versand dazu.";

    #[test]
    fn leading_point_numbers() {
        let t = "Only .75 of the 160 came; costs $.5 total. 2,5 Euro. End.";
        let got: Vec<&str> = number_spans(t).iter().map(|&(s, e)| &t[s..e]).collect();
        assert_eq!(got, [".75", "160", ".5", "2,5"]);
        assert_eq!(numbers(t)[0], crate::calc::evaluate("0.75").unwrap());
    }

    #[test]
    fn multistage_with_dead_binding() {
        let p = Program::parse("preis = 120\nrabatt = preis * 25 / 100\nunused = 999*999\nanswer = preis - rabatt + 5").unwrap();
        let (v, w) = p.eval().unwrap();
        assert_eq!(v.integer(), Some(95));
        assert_eq!((w.bindings, w.evaluated), (4, 3), "the dead binding is never computed");
        assert!(coverage(T1, &p).is_empty());
        let missing = coverage(T1, &Program::parse("answer = 120 - 30").unwrap());
        assert_eq!(missing.len(), 2, "25 and 5 unused: {missing:?}");
    }

    #[test]
    fn count_inside_arithmetic() {
        let p = Program::parse("n = count[a,b,c,d,e]{or(b,d) one(c,d,a) one(c,e,a)}; answer = 3*n + 1").unwrap();
        // the syntax the model wrote in Q10-2 (family 3), chained assignment included
        let q = Program::parse("t = n = count[a,b,c,d,e]{(b or d) and one[c,d,a] and one[c,e,a]}; answer = 3*t + 1").unwrap();
        assert_eq!(q.eval().unwrap().0, p.eval().unwrap().0);
        // a non-native conjunct goes to the bounded exhaustive path
        let r = Program::parse("answer = count[a,b,c]{(a and b) or not c}").unwrap();
        assert_eq!(r.eval().unwrap().0, Q { num: 5, den: 1 });
        let (v, w) = p.eval().unwrap();
        assert_eq!((v.integer(), w.counts), (Some(13), 1));
    }


    #[test]
    fn coverage_counts_only_live_literals() {
        // Q10-4: dead bindings and digits inside names used to count as "used"
        let text = "24 Kisten, 5 Mitarbeiter, je 9 Euro, 2 Jahre";
        let p = Program::parse("k = 24\nm = 5\nj = 2\nx_2_y = 9\nanswer = k * x_2_y").unwrap();
        let mut u: Vec<i128> = coverage(text, &p).into_iter().filter_map(|q| q.integer()).collect();
        u.sort();
        assert_eq!(u, vec![2, 5]);
    }

    #[test]
    fn percent_written_as_rate_or_factor_is_covered_and_parameterised() {
        let a = "Ein Fahrrad kostet 2000 Euro. Der Preis steigt um 10 Prozent, dann sinkt er um 20 Prozent. Wie viele Cent kosten 6 Fahrräder?";
        let b = "Ein Fahrrad kostet 1500 Euro. Der Preis steigt um 30 Prozent, dann sinkt er um 10 Prozent. Wie viele Cent kosten 4 Fahrräder?";
        let p = Program::parse("x = 2000 * 1.1; y = x * 0.8; answer = y * 6 * 100").unwrap();
        assert!(coverage(a, &p).is_empty());
        let tpl = template(a, &p).unwrap();
        assert_eq!(tpl, "v0=$0*(1+$1/100);v1=v0*(1-$2/100);answer=v1*$3*100");
        assert_eq!(instantiate(&tpl, b).unwrap().eval().unwrap().0.integer(), Some(1500 * 13 * 9 * 4 * 100 / 100));
        // a rate form: 30 Prozent as 0.30
        let c = "Ein Mantel kostet 160 Euro. Es gibt 30 Prozent Rabatt. Wie viel kostet er?";
        let q = Program::parse("r = 160 * 0.30; answer = 160 - r").unwrap();
        assert!(coverage(c, &q).is_empty());
        assert_eq!(template(c, &q).unwrap(), "v0=$0*($1/100);answer=$0-v0");
        // without a percent sign no alias: 0.3 does not cover 30
        assert_eq!(coverage("Es sind 30 Stück.", &Program::parse("answer = 0.3").unwrap()).len(), 1);
    }

    #[test]
    fn template_transfers_to_same_skeleton() {
        assert_eq!(skeleton(T1), skeleton(T2));
        let p = Program::parse("x = 120 * (100 - 25) / 100; answer = x + 5").unwrap();
        let tpl = template(T1, &p).unwrap();
        assert_eq!(tpl, "v0=$0*(100-$1)/100;answer=v0+$2");
        let q = instantiate(&tpl, T2).unwrap();
        assert_eq!(q.eval().unwrap().0.integer(), Some(79));
        // A differently named but identical program gives the same template.
        let p2 = Program::parse("netto = 120*(100-25)/100\nanswer = netto+5").unwrap();
        assert_eq!(template(T1, &p2).unwrap(), tpl);
        // Different structure, same function: equivalent; a wrong role is not.
        let p3 = Program::parse("p = 120; r = 25; v = 5; x = p - p*r/100; answer = v + x").unwrap();
        let t3 = template(T1, &p3).unwrap();
        assert_ne!(t3, tpl);
        assert!(equivalent(&tpl, &t3, 3, 8));
        let wrong = template(T1, &Program::parse("answer = 120*(100-5)/100 + 25").unwrap()).unwrap();
        assert!(!equivalent(&tpl, &wrong, 3, 8));
    }

    #[test]
    fn named_conditions_are_inlined_into_count() {
        // Q13-5 f3i0 F3 (dead junk line `schalter = {..}` included)
        let p = Program::parse("schalter = {a,b,c,d,e}; b1 = or(b,d); b2 = one(c,d,a); b3 = one(c,e,a); n = count[a,b,c,d,e]{b1 and b2 and b3}; answer = 88 + n*3*27").unwrap();
        let q = Program::parse("n = count[a,b,c,d,e]{or(b,d) one(c,d,a) one(c,e,a)}; answer = 88 + n*3*27").unwrap();
        assert_eq!(p.eval().map(|v| v.0), q.eval().map(|v| v.0));
        assert!(p.eval().is_some());
    }

    #[test]
    fn count_body_may_span_lines() {
        let p = Program::parse("n = count[a,b,c,d,e]{\n  (b or d) and\n  one(c, d, a) and\n  one(c, e, a)\n}\nanswer = n").unwrap();
        let q = Program::parse("n = count[a,b,c,d,e]{or(b,d) one(c,d,a) one(c,e,a)}; answer = n").unwrap();
        assert_eq!(p.eval().map(|v| v.0), q.eval().map(|v| v.0));
        assert!(p.eval().is_some());
    }

    #[test]
    fn solve_finds_the_unknown_of_a_proportion() {
        // 5 Maurer, 4 Mauern, 8 Tage; 2 Maurer, 9 Mauern: Maurer*Tage/Mauern constant
        let p = Program::parse("k = 5*8/4; tage = solve(2*tage/9 == k); answer = tage").unwrap();
        assert_eq!(p.eval().map(|v| v.0.integer()), Some(Some(45)));
        // inverse form (unknown in a denominator) and the unknown named answer
        let p = Program::parse("answer = solve(9/answer == 1/5)").unwrap();
        assert_eq!(p.eval().map(|v| v.0.integer()), Some(Some(45)));
        // not affine: no value
        assert!(Program::parse("answer = solve(answer*answer == 2)").unwrap().eval().is_none());
        // template keeps the unknown consistent and transfers to new numbers
        let text = "Wenn 5 Maurer für 4 Mauern 8 Tage brauchen, wie viele Tage brauchen 2 Maurer für 9 Mauern?";
        let p = Program::parse("k = 5*8/4; tage = solve(2*tage/9 == k); answer = tage").unwrap();
        let t = template(text, &p).unwrap();
        let q = instantiate(&t, "Wenn 3 Maurer für 2 Mauern 6 Tage brauchen, wie viele Tage brauchen 9 Maurer für 12 Mauern?").unwrap();
        assert_eq!(q.eval().map(|v| v.0.integer()), Some(Some(12)));
    }

    #[test]
    fn a_binding_named_count_is_an_ordinary_name() {
        let p = Program::parse("a = 0; b = 0; count = count[a,b]{a or b}; tests = count * 9; answer = tests * 2 + 1").unwrap();
        assert_eq!(p.eval().unwrap().0.integer(), Some(55));
    }

    #[test]
    fn misspelt_name_is_repaired_only_when_unambiguous() {
        let p = "gesamtes_mehl = 350 / 2 * 30; packungen = gesamte_mehl / 250; answer = packungen";
        assert_eq!(super::repair_names(p).as_deref(), Some("gesamtes_mehl = 350 / 2 * 30; packungen = gesamtes_mehl / 250; answer = packungen"));
        assert_eq!(super::repair_names("preis1 = 2; preis2 = 3; answer = preis3"), None); // two candidates
        assert_eq!(super::repair_names("a = 2; answer = a * 3"), None); // nothing to repair
    }
}