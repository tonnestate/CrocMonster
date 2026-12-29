//! Exact rational evaluation of an arithmetic expression given as text:
//! `+ - * /`, parentheses, unary minus, decimal numbers. i128 numerator and
//! denominator, every operation checked; `None` on syntax error, overflow or
//! division by zero. Used when a model writes the formula and the machine
//! computes it.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q {
    pub num: i128,
    pub den: i128,
}

pub(crate) fn gcd(a: i128, b: i128) -> i128 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

impl std::fmt::Display for Q {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        if self.den == 1 { write!(f, "{}", self.num) } else { write!(f, "{}/{}", self.num, self.den) }
    }
}

impl Q {
    fn new(num: i128, den: i128) -> Option<Self> {
        if den == 0 {
            return None;
        }
        let g = gcd(num, den).max(1);
        let s = if den < 0 { -1 } else { 1 };
        Some(Q { num: s * num / g, den: s * den / g })
    }
    pub fn add(self, o: Q) -> Option<Q> {
        Q::new(self.num.checked_mul(o.den)?.checked_add(o.num.checked_mul(self.den)?)?, self.den.checked_mul(o.den)?)
    }
    pub fn mul(self, o: Q) -> Option<Q> {
        Q::new(self.num.checked_mul(o.num)?, self.den.checked_mul(o.den)?)
    }
    pub fn neg(self) -> Option<Q> {
        Some(Q { num: self.num.checked_neg()?, den: self.den })
    }
    pub fn inv(self) -> Option<Q> {
        Q::new(self.den, self.num)
    }
    pub fn integer(self) -> Option<i128> {
        (self.den == 1).then_some(self.num)
    }
}

/// Safe recursive-descent parser over a fixed grammar; nothing is executed.
pub fn evaluate(text: &str) -> Option<Q> {
    evaluate_with(text, &|_| None)
}

type Env<'a> = &'a dyn Fn(&str) -> Option<Q>;

/// As `evaluate`, with names `[a-z_][a-z0-9_]*` resolved by `env`.
pub fn evaluate_with(text: &str, env: Env) -> Option<Q> {
    // "2 3" is not 23: digits separated only by blanks are a syntax error.
    let (mut last_digit, mut gap) = (false, false);
    for c in text.bytes() {
        if c.is_ascii_whitespace() {
            gap = true;
            continue;
        }
        if c.is_ascii_digit() && last_digit && gap {
            return None;
        }
        (last_digit, gap) = (c.is_ascii_digit(), false);
    }
    let b: Vec<u8> = text.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
    let mut i = 0;
    let v = expr(&b, &mut i, 0, env)?;
    (i == b.len()).then_some(v)
}

fn expr(b: &[u8], i: &mut usize, depth: u32, env: Env) -> Option<Q> {
    if depth > 64 {
        return None;
    }
    let mut v = term(b, i, depth, env)?;
    while let Some(&c) = b.get(*i) {
        if c != b'+' && c != b'-' {
            break;
        }
        *i += 1;
        let t = term(b, i, depth, env)?;
        v = v.add(if c == b'+' { t } else { t.neg()? })?;
    }
    Some(v)
}

fn term(b: &[u8], i: &mut usize, depth: u32, env: Env) -> Option<Q> {
    let mut v = power(b, i, depth, env)?;
    while let Some(&c) = b.get(*i) {
        if c != b'*' && c != b'/' {
            break;
        }
        *i += 1;
        let f = power(b, i, depth, env)?;
        v = v.mul(if c == b'*' { f } else { f.inv()? })?;
    }
    Some(v)
}

/// `x ^ n` / `x ** n` (right-associative) for an integer exponent |n| <= 64; anything else fails.
fn power(b: &[u8], i: &mut usize, depth: u32, env: Env) -> Option<Q> {
    let base = factor(b, i, depth, env)?;
    let op = match (b.get(*i), b.get(*i + 1)) {
        (Some(b'^'), _) => 1,
        (Some(b'*'), Some(b'*')) => 2,
        _ => return Some(base),
    };
    *i += op;
    let e = power(b, i, depth + 1, env)?.integer()?;
    if e.abs() > 64 {
        return None;
    }
    let mut v = Q { num: 1, den: 1 };
    for _ in 0..e.abs() {
        v = v.mul(base)?;
    }
    if e < 0 { v.inv() } else { Some(v) }
}

fn factor(b: &[u8], i: &mut usize, depth: u32, env: Env) -> Option<Q> {
    match *b.get(*i)? {
        b'-' => {
            *i += 1;
            factor(b, i, depth + 1, env)?.neg()
        }
        b'(' => {
            *i += 1;
            let v = expr(b, i, depth + 1, env)?;
            (b.get(*i) == Some(&b')')).then(|| *i += 1)?;
            Some(v)
        }
        c if c.is_ascii_lowercase() || c == b'_' => {
            let start = *i;
            while b.get(*i).is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'_') {
                *i += 1;
            }
            let name = std::str::from_utf8(&b[start..*i]).ok()?;
            if (name == "max" || name == "min") && b.get(*i) == Some(&b'(') {
                return minmax(name == "max", b, i, depth, env);
            }
            if FUNCS.contains(&name) && b.get(*i) == Some(&b'(') {
                let args = split_args(b, i)?;
                let vals: Option<Vec<Q>> = args.iter().map(|a| evaluate_with(a, env)).collect();
                return func(name, &vals?);
            }
            env(name)
        }
        _ => {
            let (mut num, mut den, mut frac, start) = (0i128, 1i128, false, *i);
            while let Some(&c) = b.get(*i) {
                match c {
                    b'0'..=b'9' => {
                        num = num.checked_mul(10)?.checked_add((c - b'0') as i128)?;
                        if frac {
                            den = den.checked_mul(10)?;
                        }
                    }
                    b'.' | b',' if !frac => frac = true,
                    _ => break,
                }
                *i += 1;
            }
            (*i > start).then_some(())?;
            Q::new(num, den)
        }
    }
}

/// TC-006 vocabulary: integer and list functions with ',' as argument separator (never a decimal comma inside them).
pub const FUNCS: [&str; 8] = ["gcd", "lcm", "primes", "digitsum", "median", "next", "hm", "clock"];

/// Top-level argument texts of `(a, b, ...)` starting at `b[*i] == '('`; advances past the ')'.
pub(crate) fn split_args(b: &[u8], i: &mut usize) -> Option<Vec<String>> {
    let (mut d, mut out, mut cur) = (0i32, Vec::new(), Vec::new());
    for k in *i..b.len() {
        let c = b[k];
        match c {
            b'(' | b'[' => { d += 1; if d == 1 { continue; } }
            b')' | b']' => { d -= 1; if d == 0 { out.push(String::from_utf8(cur).ok()?); *i = k + 1; return (!out.iter().any(|a: &String| a.is_empty())).then_some(out); } }
            b',' if d == 1 => { out.push(String::from_utf8(std::mem::take(&mut cur)).ok()?); continue; }
            _ => {}
        }
        cur.push(c);
    }
    None
}

/// Upper bound for primes(a, b): b <= 10^7, b - a <= 10^6.
pub const PRIME_MAX: i128 = 10_000_000;

fn int_args(v: &[Q]) -> Option<Vec<i128>> { v.iter().map(|q| q.integer()).collect() }

/// The value of one vocabulary function (exact; None outside its domain).
pub fn func(name: &str, v: &[Q]) -> Option<Q> {
    let z = |n: i128| Some(Q { num: n, den: 1 });
    match name {
        "gcd" | "lcm" if v.len() >= 2 => {
            let a = int_args(v)?;
            let mut acc = a[0].abs();
            for &x in &a[1..] {
                acc = if name == "gcd" { gcd(acc, x) } else { let g = gcd(acc, x); if g == 0 { 0 } else { (acc / g).checked_mul(x.abs())? } };
            }
            z(acc)
        }
        "primes" if v.len() == 2 => {
            let a = int_args(v)?;
            let (lo, hi) = (a[0].max(2), a[1]);
            if hi > PRIME_MAX || hi - lo > 1_000_000 { return None; }
            if hi < lo { return z(0); }
            z((lo..=hi).filter(|&x| (2..).take_while(|d| d * d <= x).all(|d| x % d != 0)).count() as i128)
        }
        "digitsum" if v.len() == 1 => {
            let mut n = v[0].integer()?.abs();
            let mut s = 0;
            while n > 0 { s += n % 10; n /= 10; }
            z(s)
        }
        "median" if !v.is_empty() && v.len() <= 15 => {
            let mut s = v.to_vec();
            s.sort_by(|a, b| (a.num * b.den).cmp(&(b.num * a.den)));
            let m = s.len() / 2;
            if s.len() % 2 == 1 { Some(s[m]) } else { s[m - 1].add(s[m])?.mul(Q { num: 1, den: 2 }) }
        }
        "next" if v.len() >= 3 => next_term(&int_args(v)?).map(|n| Q { num: n, den: 1 }),
        "hm" if v.len() == 2 => z(v[0].integer()?.checked_mul(60)?.checked_add(v[1].integer()?)?),
        "clock" if v.len() == 1 => z(v[0].integer()?.rem_euclid(1440)),
        _ => None,
    }
}

/// Next term of an integer sequence: an exact polynomial fit in the index (symbolic::fit, degree <= 2) that reproduces
/// every given term with fewer parameters than terms, else a constant integer ratio. None if neither holds.
pub fn next_term(a: &[i128]) -> Option<i128> {
    if let Some(f) = next_formula(a) {
        return f.eval(&[a.len() as i64 + 1]).map(|x| x as i128);
    }
    let ratio = (a[0] != 0 && a[1] % a[0] == 0).then(|| a[1] / a[0]).filter(|&r| a.windows(2).all(|w| w[0].checked_mul(r) == Some(w[1])));
    if let Some(r) = ratio { return a[a.len() - 1].checked_mul(r); }
    next_recurrence(a).map(|x| x.1)
}

/// Minimal linear recurrence a_i = c_1 a_{i-1} + ... + c_r a_{i-r} (TC-007F item 3), via the shared exact kernel
/// `rustedduck::observable::ScalarRecurrence::fit` (Berlekamp-Massey over Q, every observation confirmed, n >= 2r + 1)
/// and its reduced polynomial powering for the next index. The result is a hypothesis fitted to the given terms
/// (RecurrenceOrigin::Fitted), not a certified transition system. Returns (coefficients, most recent first, as numerators
/// over a common denominator, next term); None if no recurrence reproduces all terms or the next term is not an integer.
pub fn next_recurrence(a: &[i128]) -> Option<((Vec<i128>, i128), i128)> {
    use rustedduck::observable::ScalarRecurrence;
    let terms: Vec<(i128, i128)> = a.iter().map(|&x| (x, 1)).collect();
    let (rec, _) = ScalarRecurrence::fit(&terms, 1 << 16)?;
    let c = rec.coefficients(); // c[i] multiplies a_{n+i}: oldest first
    let gcd = |mut x: i128, mut y: i128| { while y != 0 { (x, y) = (y, x % y); } x.abs() };
    let den = c.iter().try_fold(1i128, |l, &(_, d)| l.checked_mul(d / gcd(l, d)))?;
    let nums: Vec<i128> = c.iter().rev().map(|&(n, d)| n.checked_mul(den / d)).collect::<Option<_>>()?;
    let ((nu, de), _) = rec.term(a.len() as u64, 1 << 16)?;
    (de != 0 && nu % de == 0).then(|| ((nums, den), nu / de))
}

/// The polynomial formula behind next_term (index i = 1..n), if one reproduces all terms with fewer parameters than terms.
pub fn next_formula(a: &[i128]) -> Option<crate::symbolic::Formula> {
    let rows: Option<Vec<(Vec<i64>, i64)>> = a.iter().enumerate().map(|(k, &y)| Some((vec![k as i64 + 1], i64::try_from(y).ok()?))).collect();
    let rows = rows?;
    let (f, matched) = crate::symbolic::fit(&rows, 3.min(a.len() - 1))?;
    (matched == a.len() && f.terms.len() < a.len()).then_some(f)
}

/// `max(a, b, ...)` / `min(a, b, ...)` with at least two arguments. ',' is also the decimal comma, so an argument list in
/// which a ',' sits between two digits ("max(1,5,2)") is ambiguous and fails rather than guessing.
fn minmax(is_max: bool, b: &[u8], i: &mut usize, depth: u32, env: Env) -> Option<Q> {
    let (open, mut d, mut close) = (*i, 0i32, None);
    for (k, &c) in b.iter().enumerate().skip(open) {
        match c {
            b'(' => d += 1,
            b')' => {
                d -= 1;
                if d == 0 {
                    close = Some(k);
                    break;
                }
            }
            b',' if d == 1 && k > 0 && b[k - 1].is_ascii_digit() && b.get(k + 1).is_some_and(u8::is_ascii_digit) => return None,
            _ => {}
        }
    }
    close?;
    *i += 1;
    let mut best = expr(b, i, depth + 1, env)?;
    let mut n = 1;
    while b.get(*i) == Some(&b',') {
        *i += 1;
        let v = expr(b, i, depth + 1, env)?;
        let gt = v.add(best.neg()?)?.num > 0;
        if gt == is_max && v != best {
            best = v;
        }
        n += 1;
    }
    (b.get(*i) == Some(&b')') && n >= 2).then(|| *i += 1)?;
    Some(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn integer_power() {
        assert_eq!(evaluate("60000*(1+0.2)^3*100").unwrap().integer(), Some(10368000));
        assert_eq!(evaluate("2**3**2").unwrap().integer(), Some(512));
        assert_eq!(evaluate("2^-1").unwrap(), Q { num: 1, den: 2 });
        assert_eq!(evaluate("2^0.5"), None);
        assert_eq!(evaluate("2^65"), None);
    }
    #[test]
    fn exact() {
        assert_eq!(evaluate("12*7 + 3*(5-2)").unwrap().integer(), Some(93));
        assert_eq!(evaluate("1/3+1/6").unwrap(), Q { num: 1, den: 2 });
        assert_eq!(evaluate("-(2.5*4)").unwrap().integer(), Some(-10));
        assert_eq!(evaluate("1/0"), None);
        assert_eq!(evaluate("2*(3"), None);
        assert_eq!(evaluate("2 3"), None);
        let env = |n: &str| (n == "x1").then_some(Q { num: 7, den: 2 });
        assert_eq!(evaluate_with("2*x1 - 1", &env).unwrap().integer(), Some(6));
        assert_eq!(evaluate_with("y + 1", &env), None);
    }
    #[test]
    fn vocabulary() {
        let e = |s: &str| evaluate(s).and_then(|q| q.integer());
        assert_eq!(e("primes(10, 30)"), Some(6));
        assert_eq!(e("primes(1,10)"), Some(4));
        assert_eq!(e("gcd(12, 18)"), Some(6));
        assert_eq!(e("lcm(4, 6, 10)"), Some(60));
        assert_eq!(e("digitsum(98765)"), Some(35));
        assert_eq!(e("median(17, 4, 23, 9, 11)"), Some(11));
        assert_eq!(evaluate("median(1, 2, 3, 4)"), Some(Q { num: 5, den: 2 }));
        assert_eq!(e("next(2, 5, 10, 17)"), Some(26));
        assert_eq!(e("next(3, 6, 12, 24)"), Some(48));
        assert_eq!(e("next(1, 2, 4, 7, 11)"), Some(16));
        assert_eq!(e("clock(hm(22, 45) + 150)"), Some(75));
        assert_eq!(e("primes(2.5, 7)"), None);
    }
    #[test]
    fn minimal_recurrence_by_hankel_rank() {
        assert_eq!(super::next_term(&[1, 1, 2, 3, 5, 8]), Some(13));
        assert_eq!(super::next_term(&[1, 3, 7, 15, 31]), Some(63));
        assert_eq!(super::next_term(&[2, 1, 3, 4, 7, 11, 18]), Some(29)); // Lucas
        assert_eq!(super::next_term(&[1, 2, 4, 8]), Some(16)); // ratio, unchanged
        assert_eq!(super::next_term(&[1, 4, 9, 16]), Some(25)); // polynomial, unchanged
        assert_eq!(super::next_term(&[1, 1, 2, 3, 5]), Some(8)); // order 2: fit on four terms, one check
        assert_eq!(super::next_term(&[1, 1, 2, 3]), None, "four terms cannot confirm order 2");
        assert_eq!(super::next_term(&[3, 1, 4, 1, 5, 9, 2]), None, "no short recurrence");
        // shape consumed by the SQL lowering: most recent coefficient first, common denominator
        assert_eq!(super::next_recurrence(&[1, 3, 7, 15, 31]), Some(((vec![3, -2], 1), 63)));
        assert_eq!(super::next_recurrence(&[64, 32, 16, 8, 4]), Some(((vec![1], 2), 2)));
    }

    #[test]
    fn min_max() {
        let env = |n: &str| match n { "a" => Some(Q { num: 125, den: 1 }), "b" => Some(Q { num: 96, den: 1 }), _ => None };
        assert_eq!(evaluate_with("max(a, b)", &env).unwrap().integer(), Some(125));
        assert_eq!(evaluate_with("min(a,b)-1", &env).unwrap().integer(), Some(95));
        assert_eq!(evaluate("max(2*3, (10/2), x)"), None); // unknown name
        assert_eq!(evaluate("max((2*3), (10/2))").unwrap().integer(), Some(6));
        assert_eq!(evaluate("max(1,5,2)"), None); // decimal comma or separator: ambiguous
        assert_eq!(evaluate("max(4)"), None);
        assert_eq!(evaluate("max(4, 2"), None);
    }
}
