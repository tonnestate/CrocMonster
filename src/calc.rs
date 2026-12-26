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

fn gcd(a: i128, b: i128) -> i128 {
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
            env(std::str::from_utf8(&b[start..*i]).ok()?)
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
}
