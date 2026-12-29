//! CrocMonster: typed CrocIR programs with verified results in RustedDuck, and
//! CrocSymbol, CrocGraph and CrocAtlas as thin layers over its version store.

// Parts of the layers are only used by the Unix-only `knowledge` module.
#![cfg_attr(not(unix), allow(dead_code))]

pub mod atlas;
pub mod calc;
pub mod compensate;
pub mod constraint;
pub mod formal;
pub mod graph;
pub mod ir;
/// RustedDuck's durable version store exists on Unix only so far.
#[cfg(unix)]
pub mod knowledge;
pub mod linear;
pub mod pipeline;
pub mod profile;
pub mod search;
pub mod select;
pub mod sqlexec;
pub mod context;
pub mod memory;
pub mod startup;
pub mod statecache;
mod runs;
pub mod store;
pub mod symbolic;
pub mod symbol;
pub mod units;

pub use rustedduck::gf2::dynamic::BitVector;
pub use rustedduck::version;
