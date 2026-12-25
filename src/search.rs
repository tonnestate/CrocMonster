//! Budgeted search route: DPLL with unit propagation on a CNF encoding, stopped after a
//! node budget. Small hard instances (Exact-One encodings of random 3-SAT, PNP T138) are
//! decided faster by a short search than by closure, which provably needs linear degree there.

use crate::constraint::{Constraint, Instance};

/// CNF clauses (literal = ±(var+1)); None if an XOR is wider than `max_xor`.
pub fn cnf(inst: &Instance, max_xor: usize) -> Option<Vec<Vec<i32>>> {
    let lit = |v: u32, pos: bool| if pos { v as i32 + 1 } else { -(v as i32 + 1) };
    let mut out = Vec::new();
    for c in &inst.constraints {
        match c {
            Constraint::ExactOne(v) => {
                out.push(v.iter().map(|&x| lit(x, true)).collect());
                for i in 0..v.len() {
                    for j in i + 1..v.len() {
                        out.push(vec![lit(v[i], false), lit(v[j], false)]);
                    }
                }
            }
            Constraint::Xor(v, p) => {
                if v.len() > max_xor {
                    return None;
                }
                for bits in 0u32..1 << v.len() {
                    if (bits.count_ones() % 2 == 1) != *p {
                        out.push(v.iter().enumerate().map(|(j, &x)| lit(x, bits >> j & 1 == 0)).collect());
                    }
                }
            }
            Constraint::Clause(l) => out.push(l.iter().map(|&(x, s)| lit(x, s)).collect()),
        }
    }
    Some(out)
}

/// Some(Some(model)) / Some(None) = UNSAT, None = budget exhausted.
pub fn dpll(n: usize, cls: &[Vec<i32>], budget: u64) -> Option<Option<Vec<bool>>> {
    fn val(a: &[i8], l: i32) -> i8 {
        let v = a[l.unsigned_abs() as usize - 1];
        if l > 0 { v } else { -v }
    }
    fn set(a: &mut [i8], l: i32, s: i8) -> usize {
        let v = l.unsigned_abs() as usize - 1;
        a[v] = if l > 0 { s } else { -s };
        v
    }
    // Ok(true) sat, Ok(false) unsat below, Err budget
    fn go(a: &mut Vec<i8>, cls: &[Vec<i32>], left: &mut u64) -> Result<bool, ()> {
        if *left == 0 {
            return Err(());
        }
        *left -= 1;
        let mut trail = Vec::new();
        let undo = |a: &mut Vec<i8>, t: &[usize]| t.iter().for_each(|&v| a[v] = 0);
        loop {
            let (mut unit, mut open) = (None, None);
            for c in cls {
                let (mut free, mut nfree, mut sat) = (None, 0, false);
                for &l in c {
                    match val(a, l) {
                        1 => {
                            sat = true;
                            break;
                        }
                        0 => {
                            nfree += 1;
                            free = Some(l);
                        }
                        _ => {}
                    }
                }
                if sat {
                    continue;
                }
                if nfree == 0 {
                    undo(a, &trail);
                    return Ok(false);
                }
                if nfree == 1 {
                    unit = free;
                    break;
                }
                open = open.or(free);
            }
            match (unit, open) {
                (Some(l), _) => trail.push(set(a, l, 1)),
                (None, None) => return Ok(true),
                (None, Some(l)) => {
                    for s in [1i8, -1] {
                        let v = set(a, l, s);
                        match go(a, cls, left) {
                            Ok(true) => return Ok(true),
                            Ok(false) => a[v] = 0,
                            Err(()) => {
                                a[v] = 0;
                                undo(a, &trail);
                                return Err(());
                            }
                        }
                    }
                    undo(a, &trail);
                    return Ok(false);
                }
            }
        }
    }
    let mut a = vec![0i8; n];
    let mut left = budget;
    match go(&mut a, cls, &mut left) {
        Ok(true) => Some(Some(a.iter().map(|&v| v == 1).collect())),
        Ok(false) => Some(None),
        Err(()) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agrees_with_brute_force_or_gives_up() {
        let mut s = 0x9e3779b97f4a7c15u64;
        let mut r = |k: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s % k
        };
        let (mut decided, mut unsat) = (0, 0);
        for _ in 0..500 {
            let n = 4 + r(6) as u32;
            let cs: Vec<Constraint> = (0..2 + r(10))
                .map(|_| {
                    let v: Vec<u32> = (0..1 + r(3)).map(|_| r(n as u64) as u32).collect();
                    match r(3) {
                        0 => Constraint::Xor(v, r(2) == 1),
                        1 => Constraint::ExactOne(v),
                        _ => Constraint::Clause(v.iter().map(|&x| (x, r(2) == 1)).collect()),
                    }
                })
                .collect();
            let inst = Instance { vars: n, constraints: cs };
            let truth = (0u32..1 << n).any(|b| inst.check(&(0..n).map(|i| b >> i & 1 == 1).collect::<Vec<_>>()));
            if let Some(ans) = dpll(n as usize, &cnf(&inst, 8).unwrap(), 1000) {
                decided += 1;
                assert_eq!(ans.is_some(), truth);
                if let Some(x) = ans {
                    assert!(inst.check(&x));
                } else {
                    unsat += 1;
                }
            }
        }
        assert!(decided > 400 && unsat > 20, "decided {decided}, unsat {unsat}");
    }
}
