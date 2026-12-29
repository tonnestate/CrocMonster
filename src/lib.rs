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
pub mod startup;
pub mod statecache;
mod runs;
pub mod store;
pub mod symbolic;
pub mod symbol;
pub mod units;
pub mod word;
// TC-007: the native inference engine E1 and its adapters are library modules of the product
#[path = "../tools/engine.rs"] #[allow(dead_code, unused_variables, unused_mut)] pub mod engine;
#[path = "../tools/tok.rs"] #[allow(dead_code)] pub mod tok;
#[path = "../tools/sample.rs"] #[allow(dead_code)] pub mod sample;
#[path = "../tools/e1.rs"] pub mod e1;
#[path = "../tools/web.rs"] pub mod web;

pub use rustedduck::gf2::dynamic::BitVector;
pub use rustedduck::version;
