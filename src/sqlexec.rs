//! E1-59: execution of a CrocFormal program as SQL in RustedDuck (TC repair 2026-12-29). The model only writes the
//! program; every arithmetic step runs as one RustedDuck query. Values are exact rationals carried as integer pairs
//! (HUGEINT numerator, positive denominator), reduced with SQL gcd after every statement; `//` is the only division used.
//! One query per live statement (inputs = RustedDuck results of earlier statements); count primitives run on the RustedDuck constraint kernels (select::count) and enter as literals.
use crate::calc::{evaluate_with, next_formula, next_term, split_args, FUNCS, Q};
use crate::formal::{count, count_body, inline_conditions, Program};
use rustedduck::database::{Database, Limits, ResultSet, Value};

/// SQL rational: (numerator, denominator) expressions.
type R = (String, String);

struct L<'a> { b: &'a [u8], i: usize, env: &'a dyn Fn(&str) -> Option<R>, val: &'a dyn Fn(&str) -> Option<Q>, aux: Vec<String> }

impl L<'_> {
    fn expr(&mut self, d: u32) -> Option<R> {
        if d > 64 { return None; }
        let mut v = self.term(d)?;
        while let Some(&c) = self.b.get(self.i) {
            if c != b'+' && c != b'-' { break; }
            self.i += 1;
            let t = self.term(d)?;
            v = (format!("({} {} {})", m(&v.0, &t.1), c as char, m(&t.0, &v.1)), m(&v.1, &t.1));
        }
        Some(v)
    }
    fn term(&mut self, d: u32) -> Option<R> {
        let mut v = self.power(d)?;
        while let Some(&c) = self.b.get(self.i) {
            if c != b'*' && c != b'/' { break; }
            if c == b'*' && self.b.get(self.i + 1) == Some(&b'*') { break; }
            self.i += 1;
            let f = self.power(d)?;
            v = if c == b'*' { (m(&v.0, &f.0), m(&v.1, &f.1)) } else { (m(&v.0, &f.1), m(&v.1, &f.0)) }; // sign of the denominator fixed at the statement
        }
        Some(v)
    }
    /// `x ^ n` / `x ** n` for an integer literal exponent 0 <= n <= 64 (as calc.rs, which also allows negative / computed exponents: those abstain here)
    fn power(&mut self, d: u32) -> Option<R> {
        let base = self.factor(d)?;
        let op = match (self.b.get(self.i), self.b.get(self.i + 1)) { (Some(b'^'), _) => 1, (Some(b'*'), Some(b'*')) => 2, _ => return Some(base) };
        self.i += op;
        let s = self.i;
        while self.b.get(self.i).is_some_and(u8::is_ascii_digit) { self.i += 1; }
        let e: usize = std::str::from_utf8(&self.b[s..self.i]).ok()?.parse().ok()?;
        if e > 64 { return None; }
        if e == 0 { return Some(("1".into(), "1".into())); }
        Some((format!("({})", vec![base.0.as_str(); e].join("*")), format!("({})", vec![base.1.as_str(); e].join("*"))))
    }
    fn factor(&mut self, d: u32) -> Option<R> {
        match *self.b.get(self.i)? {
            b'-' => { self.i += 1; let v = self.factor(d + 1)?; Some((format!("(-{})", v.0), v.1)) }
            b'(' => { self.i += 1; let v = self.expr(d + 1)?; (self.b.get(self.i) == Some(&b')')).then(|| self.i += 1)?; Some(v) }
            c if c.is_ascii_lowercase() || c == b'_' => {
                let s = self.i;
                while self.b.get(self.i).is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'_') { self.i += 1; }
                let name = std::str::from_utf8(&self.b[s..self.i]).ok()?;
                if (name == "max" || name == "min") && self.b.get(self.i) == Some(&b'(') { return self.minmax(name == "max", d); }
                if FUNCS.contains(&name) && self.b.get(self.i) == Some(&b'(') {
                    let args = split_args(self.b, &mut self.i)?;
                    return self.func(name, &args);
                }
                (self.env)(name)
            }
            _ => {
                let (s, mut num, mut den, mut frac) = (self.i, String::new(), 1u32, false);
                while let Some(&c) = self.b.get(self.i) {
                    match c { b'0'..=b'9' => { num.push(c as char); if frac { den += 1; } } b'.' | b',' if !frac => frac = true, _ => break }
                    self.i += 1;
                }
                (self.i > s && !num.is_empty() && num.len() <= 30).then_some(())?;
                let num = num.trim_start_matches('0');
                Some((if num.is_empty() { "0".into() } else { num.to_string() }, format!("1{}", "0".repeat(den as usize - 1))))
            }
        }
    }
    /// TC-006 vocabulary in SQL. Integer arguments enter as `n // d` (exact when calc agrees that they are integers; the
    /// calc cross-check in `execute`'s callers rejects any disagreement). primes() and next() need literal-valued
    /// arguments: primes runs its own RustedDuck query (sieve by cross join) and enters as a literal, like count[...];
    /// next() lowers the fitted formula.
    fn func(&mut self, name: &str, args: &[String]) -> Option<R> {
        let low: Option<Vec<R>> = args.iter().map(|a| lower_with(a, self.env, self.val).map(|(r, aux)| { self.aux.extend(aux); r })).collect();
        let a: Vec<String> = low?.into_iter().map(|(n, d)| format!("({n} // {d})")).collect();
        let one = |e: String| Some((e, "1".to_string()));
        match name {
            "gcd" if a.len() >= 2 => one(a[1..].iter().fold(format!("abs({})", a[0]), |acc, x| format!("gcd({acc}, {x})"))),
            "lcm" if a.len() >= 2 => one(a[1..].iter().fold(format!("abs({})", a[0]), |acc, x| format!("(abs({acc} * {x}) // gcd({acc}, {x}))"))),
            "hm" if a.len() == 2 => one(format!("({} * 60 + {})", a[0], a[1])),
            "clock" if a.len() == 1 => one(format!("((({} % 1440) + 1440) % 1440)", a[0])),
            "digitsum" if args.len() == 1 => { // own RustedDuck query over the powers of ten, enters as a literal (like primes)
                let n = evaluate_with(&args[0], self.val)?.integer()?.abs();
                let pw: Vec<String> = (0..38).map(|k| format!("(CAST({} AS HUGEINT))", 10i128.pow(k))).collect();
                let q = format!("SELECT sum((CAST({n} AS HUGEINT) // p) % 10) FROM (VALUES {}) t(p)", pw.join(", "));
                let mut db = Database::new(Limits::default());
                let r = db.execute(&q).ok()?;
                let ResultSet::Rows { rows, .. } = r else { return None };
                let v = match rows.first()?.first()? { Value::Integer(x) => *x, Value::Count(x) | Value::Unsigned(x) => *x as i128, Value::Decimal(d) => d.to_string().split('.').next()?.parse().ok()?, _ => return None };
                self.aux.push(q);
                one(v.to_string())
            }
            "median" if !args.is_empty() && args.len() <= 1000 => { // own query: values scaled to a common denominator, ordered in SQL
                let v: Vec<Q> = args.iter().map(|x| evaluate_with(x, self.val)).collect::<Option<_>>()?;
                let l = v.iter().try_fold(1i128, |l, q| { let g = crate::calc::gcd(l, q.den).max(1); (l / g).checked_mul(q.den) })?;
                let ks: Vec<String> = v.iter().map(|q| Some(format!("(CAST({} AS HUGEINT))", q.num.checked_mul(l / q.den)?))).collect::<Option<_>>()?;
                let (take, off) = if v.len() % 2 == 1 { (1, v.len() / 2) } else { (2, v.len() / 2 - 1) };
                let q = format!("SELECT sum(k) FROM (SELECT k FROM (VALUES {}) t(k) ORDER BY k LIMIT {take} OFFSET {off}) u", ks.join(", "));
                let mut db = Database::new(Limits::default());
                let ResultSet::Rows { rows, .. } = db.execute(&q).ok()? else { return None };
                let sum = match rows.first()?.first()? { Value::Integer(x) => *x, Value::Decimal(d) => d.to_string().split('.').next()?.parse().ok()?, _ => return None };
                self.aux.push(q);
                Some((sum.to_string(), (l * take as i128).to_string()))
            }
            "primes" if args.len() == 2 => {
                let v: Vec<i128> = args.iter().map(|x| evaluate_with(x, self.val)?.integer()).collect::<Option<_>>()?;
                let (n, q) = primes_sql(v[0], v[1])?;
                self.aux.extend(q);
                one(n.to_string())
            }
            "next" if args.len() >= 3 => {
                let v: Vec<i128> = args.iter().map(|x| evaluate_with(x, self.val)?.integer()).collect::<Option<_>>()?;
                let at = (v.len() + 1).to_string();
                if let Some(f) = next_formula(&v) {
                    let e = f.show(&["i"]);
                    let env = |n: &str| (n == "i").then(|| (at.clone(), "1".to_string()));
                    return lower_with(&e, &env, &|_| None).map(|x| x.0);
                }
                let ratio = v[0] != 0 && v[1] % v[0] == 0 && v.windows(2).all(|w| w[0].checked_mul(v[1] / v[0]) == Some(w[1]));
                if !ratio {
                    // minimal linear recurrence (calc::next_recurrence): sum of c_j * a_(n-j) over the common denominator, as SQL
                    let ((c, den), _) = crate::calc::next_recurrence(&v)?;
                    let e = format!("({}) / {den}", c.iter().enumerate().map(|(j, cj)| format!("({cj}) * ({})", v[v.len() - 1 - j])).collect::<Vec<_>>().join(" + "));
                    return lower_with(&e, &|_| None, &|_| None).map(|x| x.0);
                }
                let t = next_term(&v)?; // constant ratio: last * r, as SQL
                let r = t / v[v.len() - 1];
                one(format!("({} * {r})", v[v.len() - 1]))
            }
            _ => None,
        }
    }
    /// max/min of at least two arguments; a ',' between two digits is ambiguous (decimal comma) and fails, as in calc.rs
    fn minmax(&mut self, is_max: bool, d: u32) -> Option<R> {
        self.i += 1;
        let mut args = vec![self.expr(d + 1)?];
        while self.b.get(self.i) == Some(&b',') { self.i += 1; args.push(self.expr(d + 1)?); }
        (self.b.get(self.i) == Some(&b')') && args.len() >= 2).then(|| self.i += 1)?;
        let mut best = args[0].clone();
        for a in &args[1..] { // denominators are positive inside a statement only after reduction, so compare via the sign of the product
            let cmp = format!("({}*{}*{}*{}) {} ({}*{}*{}*{})", a.0, best.1, a.1, best.1, if is_max { ">" } else { "<" }, best.0, a.1, a.1, best.1);
            best = (format!("(CASE WHEN {cmp} THEN {} ELSE {} END)", a.0, best.0), format!("(CASE WHEN {cmp} THEN {} ELSE {} END)", a.1, best.1));
        }
        Some(best)
    }
}

/// SQL product that drops factors equal to 1 (keeps expressions under RustedDuck's size cap).
fn m(a: &str, b: &str) -> String { match (a, b) { ("1", x) | (x, "1") => x.to_string(), _ => format!("({a}*{b})") } }


fn lower_with(e: &str, env: &dyn Fn(&str) -> Option<R>, val: &dyn Fn(&str) -> Option<Q>) -> Option<(R, Vec<String>)> {
    let b: Vec<u8> = e.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
    let mut l = L { b: &b, i: 0, env, val, aux: Vec::new() };
    let v = l.expr(0)?;
    (l.i == b.len()).then_some((v, l.aux))
}

/// Count primes in [lo, hi] with RustedDuck: candidates x cross-joined with divisors y <= isqrt(hi), composites removed.
/// The join output limit (10^6 rows) is respected by splitting the range into chunks (at most 400 queries).
fn primes_sql(lo: i128, hi: i128) -> Option<(i128, Vec<String>)> {
    let lo = lo.max(2);
    if hi > crate::calc::PRIME_MAX || hi - lo > 1_000_000 { return None; }
    if hi < lo { return Some((0, vec![])); }
    let s = (1..).take_while(|d: &i128| d * d <= hi).last().unwrap_or(1);
    let chunk = (900_000 / s.max(1)).max(1);
    if (hi - lo + 1) * s > 3_000_000 { return None; } // ~3 s of cross join at most (measured 2026-12-29: 1..10^5 took 115 s)
    let mut db = Database::new(Limits { max_result_rows: 1_000_000, ..Limits::default() });
    let (mut total, mut qs, mut a) = (0i128, Vec::new(), lo);
    while a <= hi {
        let b = (a + chunk - 1).min(hi);
        let q = format!("WITH c AS (SELECT x FROM range({a}, {}) t(x)), d AS (SELECT y FROM range(2, {}) t(y)), p AS (SELECT c.x AS x, d.y AS y FROM c, d), \
            f AS (SELECT x FROM p WHERE y*y <= x AND x % y = 0) SELECT (SELECT count(*) FROM c) - (SELECT count(DISTINCT x) FROM f)", b + 1, s + 1);
        let r = db.execute(&q);
        if std::env::var("CROC_SQLDBG").is_ok() { eprintln!("PQ {a}-{b} => {r:?}"); }
        let ResultSet::Rows { rows, .. } = r.ok()? else { return None };
        total += match rows.first()?.first()? { Value::Count(n) => *n as i128, Value::Integer(n) => *n, _ => return None };
        if qs.len() < 3 { qs.push(q); }
        a = b + 1;
    }
    Some((total, qs))
}


/// Run the program in RustedDuck, one query per live statement: the inputs of a statement are the exact values RustedDuck
/// returned for the earlier statements (literals), so no query grows with the program (RustedDuck caps a query at 256 scalar
/// nodes, which a single WITH chain exceeded at about nine statements, TC-006 m3/m4). Returns (exact value, executed queries;
/// the last line is the query of `answer`). None: not lowerable, SQL error (overflow, division by zero), or no answer.
pub fn execute(p: &Program) -> Option<(Q, String)> {
    let live = p.live();
    let mut db = Database::new(Limits::default());
    let mut got: std::collections::HashMap<String, Q> = Default::default();
    let mut log: Vec<String> = Vec::new();
    let mut ans = None;
    let dbg = std::env::var("CROC_SQLDBG").is_ok();
    for (k, (n, e)) in p.stmts.iter().enumerate() {
        if !live.contains(&k) { continue; }
        let env = |x: &str| got.get(x).map(|q| (if q.num < 0 { format!("({})", q.num) } else { q.num.to_string() }, q.den.to_string()));
        let val = |x: &str| got.get(x).copied();
        let mut ctes: Vec<String> = Vec::new();
        let raw: R = if let Some(rest) = count_body(e) {
            let c = count(&inline_conditions(rest, &p.stmts[..k]))?;
            (c.num.to_string(), c.den.to_string())
        } else if let Some(eq) = e.trim().strip_prefix("solve(").and_then(|r| r.strip_suffix(')')) {
            // affine solve as in formal::solve: f(t) = lhs - rhs at t = 1, 2; root = 1 - f(1)/(f(2)-f(1)); kept only if f(root) = 0
            let (l, r) = eq.split_once("==").or_else(|| eq.split_once('='))?;
            let f = |t: &R| -> Option<R> {
                let env2 = |x: &str| if x == n { Some(t.clone()) } else { env(x) };
                let (a, b) = (lower_with(l, &env2, &val)?.0, lower_with(r, &env2, &val)?.0);
                Some((format!("({} - {})", m(&a.0, &b.1), m(&b.0, &a.1)), m(&a.1, &b.1)))
            };
            let (p1, p2) = (f(&("1".into(), "1".into()))?, f(&("2".into(), "1".into()))?);
            ctes.push(format!("s0 AS (SELECT {} AS p1n, {} AS p1d)", p1.0, p1.1));
            ctes.push(format!("s1 AS (SELECT *, {} AS p2n, {} AS p2d FROM s0)", p2.0, p2.1));
            ctes.push("s2 AS (SELECT *, (p2n*p1d - p1n*p2d) AS dn, (p2d*p1d) AS dd FROM s1)".into());
            ctes.push("s3 AS (SELECT *, (dn*p1d - p1n*dd) AS rootn, (dn*p1d) AS rootd FROM s2)".into());
            let chk = f(&("rootn".into(), "rootd".into()))?;
            ctes.push(format!("s4 AS (SELECT *, {} AS cn FROM s3)", chk.0));
            ("(CASE WHEN cn = 0 AND rootd <> 0 THEN rootn ELSE NULL END)".into(), "rootd".into())
        } else {
            let (r, a) = lower_with(e, &env, &val)?;
            log.extend(a.iter().map(|q| format!("-- kernel query (RustedDuck): {q}")));
            r
        };
        let from = if ctes.is_empty() { String::new() } else { format!(" FROM s{}", ctes.len() - 1) };
        let star = if ctes.is_empty() { "" } else { "*, " };
        ctes.push(format!("s{} AS (SELECT {star}{} AS rn, {} AS rd{from})", ctes.len(), raw.0, raw.1));
        let q = format!("WITH {} SELECT (CASE WHEN rd < 0 THEN -1 ELSE 1 END) * (rn // gcd(rn, rd)), abs(rd) // gcd(rn, rd) FROM s{}", ctes.join(", "), ctes.len() - 1);
        let r = db.execute(&q);
        if dbg { eprintln!("SQL {q}\n=> {r:?}"); }
        let ResultSet::Rows { rows, .. } = r.ok()? else { return None };
        let int = |v: &Value| match v { Value::Integer(x) => Some(*x), _ => None };
        let (num, den) = (int(rows.first()?.first()?)?, int(rows.first()?.get(1)?)?);
        if den <= 0 { return None; }
        got.insert(n.clone(), Q { num, den });
        log.push(format!("-- {n}: {q}"));
        if n == "answer" { ans = Some(Q { num, den }); }
    }
    let v = ans?;
    // the last line is the answer's query without its label (callers show and inspect it)
    if let Some(l) = log.last_mut() { if let Some(i) = l.find(": WITH ") { *l = l[i + 2..].to_string(); } }
    Some((v, log.join("\n")))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn run(s: &str) -> Option<Q> { execute(&Program::parse(s).unwrap()).map(|x| x.0) }
    #[test]
    fn programs_run_in_rustedduck_and_match_calc() {
        for s in ["start = 600; e = 40; m = 10; g = m*e; v = start + g; z = v*0.02; answer = v + z - 30",
                  "answer = 256/16 + 7*9", "a = 1/4; b = 1/3; answer = a + b", "answer = 13^2 - 12**2", "x = 7; answer = -x/2 + max(3, 4.5)",
                  "p = 40; r = 25; answer = p - p*r/100", "answer = min(2,5) * 3", "n = count[a,b,c]{or(a,b,c)}; answer = n*2"] {
            let p = Program::parse(s).unwrap();
            assert_eq!(run(s), p.eval().map(|v| v.0), "{s}");
        }
        assert_eq!(run("answer = 5/0"), None);
        for s in ["x = solve(2*x == 4); answer = x", "a = 10; b = 30; answer = primes(a, b)", "answer = primes(1, 1000)", "answer = gcd(84, 126) + lcm(4, 6)",
                  "answer = digitsum(98765)", "answer = median(17, 4, 23, 9, 11)", "answer = median(1, 2, 3, 4)", "answer = next(2, 5, 10, 17)", "answer = next(3, 6, 12, 24)",
                  "answer = clock(hm(22, 45) + 150)", "start = 100; n = 4; e = solve(start - n*e - 15 == 25); answer = e", "answer = median(-3/2, 1/3, 2)",
                  // TC-006 m3: eleven statements exceeded RustedDuck's 256-node cap as one WITH chain
                  "initial = 600; monthly_deposit = 40; months = 10; interest_rate = 0.02; final_withdrawal = 30; total_deposits = monthly_deposit * months; balance_before_interest = initial + total_deposits; interest_amount = balance_before_interest * interest_rate; balance_after_interest = balance_before_interest + interest_amount; final_balance = balance_after_interest - final_withdrawal; answer = final_balance"] {
            let p = Program::parse(s).unwrap_or_else(|| panic!("parse {s}"));
            assert_eq!(run(s), p.eval().map(|v| v.0), "{s}");
            assert!(run(s).is_some(), "{s}");
        }
    }
}
