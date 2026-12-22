//! CrocMonster foundation (milestone M1): a typed CrocIR program over bit
//! vectors, a portable interpreter, and verified persistence in RustedDuck.

pub mod ir;
pub mod store;

pub use rustedduck::gf2::dynamic::BitVector;
