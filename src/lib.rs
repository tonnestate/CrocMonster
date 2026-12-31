//! CrocMonster: typed CrocIR programs with verified results in RustedDuck, and
//! CrocSymbol, CrocGraph and CrocAtlas as thin layers over its version store.

// Parts of the layers are only used by the Unix-only `knowledge` module.
#![cfg_attr(not(unix), allow(dead_code))]

pub mod atlas;
pub mod assess;
pub mod calc;
pub mod compensate;
pub mod constraint;
pub mod formal;
pub mod graph;
pub mod ir;
/// RustedDuck's durable version store exists on Unix only so far.
#[cfg(unix)]
pub mod knowledge;
pub mod lexicon;
pub mod ling;
pub mod input;
pub mod intent;
pub mod exact;
pub mod linear;
pub mod pipeline;
pub mod profile;
pub mod search;
pub mod select;
pub mod sqlexec;
pub mod context;
pub mod memory;
pub mod numread;
pub mod startup;
pub mod statecache;
mod runs;
pub mod store;
pub mod symbolic;
pub mod symbol;
pub mod translate;
pub mod units;
pub mod word;
// TC-007: the native inference engine E1 and its adapters are library modules of the product
// TC-010: they live in the separately installable package `crocmonster-runtime` (same source files); old paths unchanged
pub use crocmonster_runtime::{e1, engine, sample, tok};
#[path = "../tools/web.rs"] pub mod web;

pub use rustedduck::gf2::dynamic::BitVector;
pub use rustedduck::version;
