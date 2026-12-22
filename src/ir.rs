//! CrocIR: typed, hash-consed, immutable programs.
//!
//! Bit algebra belongs to RustedDuck (`BitVector`); this module only types,
//! identifies and sequences operations.

use rustedduck::gf2::dynamic::BitVector;
use std::borrow::Cow;
use std::collections::HashMap;

pub type Hash = [u8; 32];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Type {
    /// Bit vector of a fixed width.
    Bits(usize),
    /// Unsigned integer count.
    Count,
}

/// Index of an operation in the program that created it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Node(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Op {
    Input(usize),
    Xor(Node, Node),
    And(Node, Node),
    Popcount(Node),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    Bits(BitVector),
    Count(u64),
}

impl Value {
    pub fn ty(&self) -> Type {
        match self {
            Value::Bits(v) => Type::Bits(v.width()),
            Value::Count(_) => Type::Count,
        }
    }

    /// Canonical encoding: tag, then little-endian 64-bit words.
    pub fn encode(&self) -> Vec<u8> {
        match self {
            Value::Bits(v) => {
                let mut out = vec![0];
                out.extend((v.width() as u64).to_le_bytes());
                out.extend(v.words().iter().flat_map(|w| w.to_le_bytes()));
                out
            }
            Value::Count(n) => {
                let mut out = vec![1];
                out.extend(n.to_le_bytes());
                out
            }
        }
    }

    /// Inverse of [`Value::encode`]; `None` for every non-canonical input.
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let (&tag, rest) = bytes.split_first()?;
        if rest.len() % 8 != 0 {
            return None;
        }
        let mut words = rest
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().expect("8-byte chunk")));
        let head = words.next()?;
        match tag {
            0 => BitVector::from_words(usize::try_from(head).ok()?, words.collect())
                .ok()
                .map(Value::Bits),
            1 => words.next().is_none().then_some(Value::Count(head)),
            _ => None,
        }
    }
}

/// Caller-chosen resource bounds, checked while the program is built.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub max_nodes: usize,
    /// Sum of the widths of all bit-vector nodes: bounds interpreter memory.
    pub max_total_bits: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnknownNode,
    /// Operand types do not fit the operation.
    TypeMismatch,
    LimitExceeded,
    /// Number or types of the supplied inputs differ from the program.
    InputMismatch,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnknownNode => "unknown node",
            Error::TypeMismatch => "operand types do not fit the operation",
            Error::LimitExceeded => "resource limit exceeded",
            Error::InputMismatch => "inputs do not match the program",
        })
    }
}
impl std::error::Error for Error {}

/// Builds a program. Every accepted node is already type-checked.
#[derive(Debug)]
pub struct Builder {
    ops: Vec<Op>,
    types: Vec<Type>,
    seen: HashMap<Op, Node>,
    limits: Limits,
    bits: usize,
}

impl Builder {
    pub fn new(limits: Limits) -> Self {
        Self { ops: vec![], types: vec![], seen: HashMap::new(), limits, bits: 0 }
    }

    fn ty(&self, n: Node) -> Result<Type, Error> {
        self.types.get(n.0 as usize).copied().ok_or(Error::UnknownNode)
    }

    fn push(&mut self, op: Op, ty: Type) -> Result<Node, Error> {
        let bits = match ty {
            Type::Bits(w) => self.bits.checked_add(w).ok_or(Error::LimitExceeded)?,
            Type::Count => self.bits,
        };
        if self.ops.len() >= self.limits.max_nodes || bits > self.limits.max_total_bits {
            return Err(Error::LimitExceeded);
        }
        let node = Node(u32::try_from(self.ops.len()).map_err(|_| Error::LimitExceeded)?);
        self.bits = bits;
        self.ops.push(op);
        self.types.push(ty);
        Ok(node)
    }

    /// Reuses an identical pure operation instead of adding a second one.
    fn cons(&mut self, op: Op, ty: Type) -> Result<Node, Error> {
        if let Some(&n) = self.seen.get(&op) {
            return Ok(n);
        }
        let node = self.push(op, ty)?;
        self.seen.insert(op, node);
        Ok(node)
    }

    fn same_width(&self, a: Node, b: Node) -> Result<Type, Error> {
        match (self.ty(a)?, self.ty(b)?) {
            (Type::Bits(x), Type::Bits(y)) if x == y => Ok(Type::Bits(x)),
            _ => Err(Error::TypeMismatch),
        }
    }

    /// Declares the next input. Inputs are positional and never merged.
    pub fn input(&mut self, width: usize) -> Result<Node, Error> {
        self.push(Op::Input(width), Type::Bits(width))
    }

    pub fn xor(&mut self, a: Node, b: Node) -> Result<Node, Error> {
        let ty = self.same_width(a, b)?;
        self.cons(Op::Xor(a, b), ty)
    }

    pub fn and(&mut self, a: Node, b: Node) -> Result<Node, Error> {
        let ty = self.same_width(a, b)?;
        self.cons(Op::And(a, b), ty)
    }

    pub fn popcount(&mut self, a: Node) -> Result<Node, Error> {
        match self.ty(a)? {
            Type::Bits(_) => self.cons(Op::Popcount(a), Type::Count),
            Type::Count => Err(Error::TypeMismatch),
        }
    }

    pub fn finish(self, output: Node) -> Result<Program, Error> {
        self.ty(output)?;
        let hash = blake3::hash(&encode(&self.ops, output)).into();
        Ok(Program { ops: self.ops, output, hash })
    }
}

const MAGIC: &[u8] = b"crocir-v2\0";

/// Header, one 17-byte record per operation, 0xFF, output index.
fn encode(ops: &[Op], output: Node) -> Vec<u8> {
    let mut out = Vec::with_capacity(MAGIC.len() + ops.len() * 17 + 5);
    out.extend(MAGIC);
    for op in ops {
        let (tag, a, b): (u8, u64, u64) = match *op {
            Op::Input(w) => (0, w as u64, 0),
            Op::Xor(a, b) => (1, a.0.into(), b.0.into()),
            Op::And(a, b) => (2, a.0.into(), b.0.into()),
            Op::Popcount(a) => (3, a.0.into(), 0),
        };
        out.push(tag);
        out.extend(a.to_le_bytes());
        out.extend(b.to_le_bytes());
    }
    out.push(255);
    out.extend(output.0.to_le_bytes());
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    ops: Vec<Op>,
    output: Node,
    hash: Hash,
}

impl Program {
    /// Identity of the program text: equal hashes mean equal operation lists.
    pub fn hash(&self) -> Hash {
        self.hash
    }

    /// Canonical bytes; [`Program::hash`] is their BLAKE3 digest.
    pub fn encode(&self) -> Vec<u8> {
        encode(&self.ops, self.output)
    }

    /// Rebuilds a program through the [`Builder`], so that stored bytes pass
    /// the same type and limit checks as new code. `None` for anything that
    /// is not the canonical encoding of a valid program.
    pub fn decode(bytes: &[u8], limits: Limits) -> Option<Self> {
        let body = bytes.strip_prefix(MAGIC)?;
        let (ops, end) = body.split_at(body.len().checked_sub(5)?);
        if ops.len() % 17 != 0 {
            return None;
        }
        let node = |n: u64| u32::try_from(n).ok().map(Node);
        let mut p = Builder::new(limits);
        for op in ops.chunks_exact(17) {
            let a = u64::from_le_bytes(op[1..9].try_into().expect("8 bytes"));
            let b = u64::from_le_bytes(op[9..].try_into().expect("8 bytes"));
            match op[0] {
                0 => p.input(usize::try_from(a).ok()?),
                1 => p.xor(node(a)?, node(b)?),
                2 => p.and(node(a)?, node(b)?),
                3 => p.popcount(node(a)?),
                _ => return None,
            }
            .ok()?;
        }
        let output = Node(u32::from_le_bytes(end[1..].try_into().expect("4 bytes")));
        let program = p.finish(output).ok()?;
        // Rejects duplicate operations, swapped operands and unused fields.
        (program.encode() == bytes).then_some(program)
    }

    fn check_inputs(&self, inputs: &[BitVector]) -> Result<(), Error> {
        let declared = self.ops.iter().filter_map(|op| match op {
            Op::Input(w) => Some(*w),
            _ => None,
        });
        if declared.eq(inputs.iter().map(BitVector::width)) {
            Ok(())
        } else {
            Err(Error::InputMismatch)
        }
    }

    /// Portable reference interpreter.
    // ponytail: keeps every node value alive (bounded by max_total_bits);
    // free values after their last use if larger programs need it.
    pub fn run(&self, inputs: &[BitVector]) -> Result<Value, Error> {
        self.check_inputs(inputs)?;
        // Inputs are borrowed; only operations allocate.
        let mut next = inputs.iter();
        let mut values: Vec<Slot> = Vec::with_capacity(self.ops.len());
        for op in &self.ops {
            let bits = |n: Node| match &values[n.0 as usize] {
                Slot::Bits(v) => v.as_ref(),
                Slot::Count(_) => unreachable!("builder checked operand types"),
            };
            let value = match *op {
                Op::Input(_) => Slot::Bits(Cow::Borrowed(next.next().expect("inputs checked"))),
                Op::Xor(a, b) => {
                    let mut v = bits(a).clone();
                    v.xor_assign(bits(b)).expect("builder checked widths");
                    Slot::Bits(Cow::Owned(v))
                }
                Op::And(a, b) => {
                    let mut v = bits(a).clone();
                    v.and_assign(bits(b)).expect("builder checked widths");
                    Slot::Bits(Cow::Owned(v))
                }
                Op::Popcount(a) => Slot::Count(bits(a).count_ones()),
            };
            values.push(value);
        }
        Ok(match values.swap_remove(self.output.0 as usize) {
            Slot::Bits(v) => Value::Bits(v.into_owned()),
            Slot::Count(n) => Value::Count(n),
        })
    }
}

enum Slot<'a> {
    Bits(Cow<'a, BitVector>),
    Count(u64),
}

/// Digest of an ordered input list.
pub fn input_digest(inputs: &[BitVector]) -> Hash {
    let mut h = blake3::Hasher::new();
    h.update(b"crocin-v2\0");
    let mut block = [0u8; 16384];
    for v in inputs {
        // The width precedes the words, so the list encoding is unambiguous.
        h.update(&(v.width() as u64).to_le_bytes());
        // 16 KiB blocks let BLAKE3 hash several chunks at once.
        for chunk in v.words().chunks(2048) {
            for (out, w) in block.chunks_exact_mut(8).zip(chunk) {
                out.copy_from_slice(&w.to_le_bytes());
            }
            h.update(&block[..chunk.len() * 8]);
        }
    }
    *h.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: Limits = Limits { max_nodes: 100, max_total_bits: 1 << 20 };

    fn bools(seed: u64, width: usize) -> Vec<bool> {
        let mut s = seed;
        (0..width)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                s >> 63 != 0
            })
            .collect()
    }

    fn pack(bits: &[bool]) -> BitVector {
        let on: Vec<usize> = (0..bits.len()).filter(|&i| bits[i]).collect();
        BitVector::from_indices(bits.len(), &on).unwrap()
    }

    #[test]
    fn operations_match_a_bit_by_bit_reference() {
        for width in [0, 1, 2, 63, 64, 65, 127, 128, 129, 1000, 4099] {
            for seed in 0..8 {
                let (a, b) = (bools(seed, width), bools(seed + 1000, width));
                let input = [pack(&a), pack(&b)];
                let zip = |f: fn(bool, bool) -> bool| -> Vec<bool> {
                    a.iter().zip(&b).map(|(&x, &y)| f(x, y)).collect()
                };
                let xor = zip(|x, y| x != y);
                let and = zip(|x, y| x && y);
                let ones = |v: &[bool]| Value::Count(v.iter().filter(|&&x| x).count() as u64);
                let eval = |f: &dyn Fn(&mut Builder, Node, Node) -> Node| {
                    let mut p = Builder::new(LIMITS);
                    let (x, y) = (p.input(width).unwrap(), p.input(width).unwrap());
                    let out = f(&mut p, x, y);
                    p.finish(out).unwrap().run(&input).unwrap()
                };
                assert_eq!(eval(&|p, x, y| p.xor(x, y).unwrap()), Value::Bits(pack(&xor)));
                assert_eq!(eval(&|p, x, y| p.and(x, y).unwrap()), Value::Bits(pack(&and)));
                let hamming = |p: &mut Builder, x, y| {
                    let d = p.xor(x, y).unwrap();
                    p.popcount(d).unwrap()
                };
                assert_eq!(eval(&hamming), ones(&xor));
            }
        }
    }

    #[test]
    fn invalid_programs_and_inputs_are_rejected() {
        let mut p = Builder::new(LIMITS);
        let (a, b) = (p.input(64).unwrap(), p.input(65).unwrap());
        let n = p.popcount(a).unwrap();
        assert_eq!(p.xor(a, b), Err(Error::TypeMismatch));
        assert_eq!(p.and(a, n), Err(Error::TypeMismatch));
        assert_eq!(p.popcount(n), Err(Error::TypeMismatch));
        assert_eq!(p.popcount(Node(99)), Err(Error::UnknownNode));
        let p = p.finish(n).unwrap();
        let (x, y) = (BitVector::zero(64), BitVector::zero(65));
        assert_eq!(p.run(&[x.clone()]), Err(Error::InputMismatch));
        assert_eq!(p.run(&[y.clone(), x.clone()]), Err(Error::InputMismatch));
        assert_eq!(p.run(&[x.clone(), y.clone(), x.clone()]), Err(Error::InputMismatch));
        assert_eq!(p.run(&[x, y]), Ok(Value::Count(0)));
        assert_eq!(Builder::new(LIMITS).finish(Node(0)).err(), Some(Error::UnknownNode));
    }

    #[test]
    fn limits_hold_and_identical_operations_are_shared() {
        let mut p = Builder::new(Limits { max_nodes: 3, max_total_bits: 192 });
        let (a, b) = (p.input(64).unwrap(), p.input(64).unwrap());
        let x = p.xor(a, b).unwrap();
        assert_eq!(p.xor(a, b), Ok(x));
        assert_eq!(p.and(a, b), Err(Error::LimitExceeded));
        let mut p = Builder::new(Limits { max_nodes: 9, max_total_bits: 100 });
        p.input(64).unwrap();
        assert_eq!(p.input(64), Err(Error::LimitExceeded));
        assert_eq!(p.input(usize::MAX), Err(Error::LimitExceeded));
    }

    #[test]
    fn hash_is_stable_and_separates_programs() {
        let build = |and: bool, count: bool| {
            let mut p = Builder::new(LIMITS);
            let (a, b) = (p.input(8).unwrap(), p.input(8).unwrap());
            let c = if and { p.and(a, b) } else { p.xor(a, b) }.unwrap();
            let n = p.popcount(c).unwrap();
            p.finish(if count { n } else { c }).unwrap().hash()
        };
        assert_eq!(build(true, true), build(true, true));
        let all = [build(true, true), build(true, false), build(false, true), build(false, false)];
        for i in 0..4 {
            for j in 0..i {
                assert_ne!(all[i], all[j]);
            }
        }
    }

    /// Stored receipts depend on these encodings. The expected digests were
    /// computed by a separate implementation of the BLAKE3 specification.
    #[test]
    fn digests_keep_their_format() {
        let hex = |h: Hash| h.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let mut p = Builder::new(LIMITS);
        let (a, b) = (p.input(65).unwrap(), p.input(65).unwrap());
        let d = p.xor(a, b).unwrap();
        let n = p.popcount(d).unwrap();
        assert_eq!(
            hex(p.finish(n).unwrap().hash()),
            "f16a7ca50c7f72934ffe7f04045816ec3f09dc1caf4325a1b3fc55fea117e6cb"
        );
        let v = |on: &[usize]| BitVector::from_indices(65, on).unwrap();
        assert_eq!(
            hex(input_digest(&[v(&[0, 1, 64]), v(&[1, 2])])),
            "fe7edbd2e27b82eb5c3924f6dd755b53beebe72a8e604e1c032e32c69ecdf8d7"
        );
        // Block boundary: 2049 words are hashed exactly like single words.
        let long = BitVector::from_words(2049 * 64, (0..2049).collect()).unwrap();
        let mut h = blake3::Hasher::new();
        h.update(b"crocin-v2\0");
        h.update(&(2049u64 * 64).to_le_bytes());
        for w in 0..2049u64 {
            h.update(&w.to_le_bytes());
        }
        assert_eq!(input_digest(&[long]), *h.finalize().as_bytes());
    }

    #[test]
    fn values_round_trip_and_noncanonical_bytes_fail() {
        for v in [
            Value::Count(u64::MAX),
            Value::Bits(BitVector::zero(0)),
            Value::Bits(BitVector::from_indices(65, &[0, 64]).unwrap()),
        ] {
            let bytes = v.encode();
            assert_eq!(Value::decode(&bytes), Some(v));
            assert_eq!(Value::decode(&bytes[..bytes.len() - 1]), None);
        }
        let mut tail = Value::Bits(BitVector::zero(65)).encode();
        *tail.last_mut().unwrap() = 1; // sets a bit beyond the width
        assert_eq!(Value::decode(&tail), None);
        assert_eq!(Value::decode(&[]), None);
        assert_eq!(Value::decode(&[7; 9]), None);
    }

    #[test]
    fn stored_programs_decode_only_from_canonical_bytes() {
        let mut p = Builder::new(LIMITS);
        let (x, y) = (p.input(65).unwrap(), p.input(65).unwrap());
        let d = p.xor(x, y).unwrap();
        let out = p.popcount(d).unwrap();
        let program = p.finish(out).unwrap();
        let bytes = program.encode();
        assert_eq!(program.hash(), *blake3::hash(&bytes).as_bytes());
        assert_eq!(Program::decode(&bytes, LIMITS), Some(program.clone()));
        assert_eq!(Program::decode(&bytes, Limits { max_nodes: 3, ..LIMITS }), None);
        for cut in 0..bytes.len() {
            assert_eq!(Program::decode(&bytes[..cut], LIMITS), None, "cut {cut}");
        }
        // Every accepted single-byte change is a different, canonical program.
        for i in 0..bytes.len() {
            for flip in 1..=255u8 {
                let mut other = bytes.clone();
                other[i] ^= flip;
                if let Some(q) = Program::decode(&other, LIMITS) {
                    assert_eq!(q.encode(), other);
                    assert_ne!(q.hash(), program.hash());
                }
            }
        }
    }
}
