//! CrocMonster E1 inference runtime as its own package. The sources are the ones CrocMonster has always compiled
//! (`tools/engine.rs`, `tok.rs`, `sample.rs`, `e1.rs`): one implementation, no copy. CrocMonster re-exports these modules
//! under their old paths (`crocmonster::{engine, tok, sample, e1}`). Stable surface and semantics: INTERFACES.md §8.
#[path = "../../tools/engine.rs"] #[allow(dead_code, unused_variables, unused_mut)] pub mod engine;
#[path = "../../tools/tok.rs"] #[allow(dead_code)] pub mod tok;
#[path = "../../tools/sample.rs"] #[allow(dead_code)] pub mod sample;
#[path = "../../tools/e1.rs"] pub mod e1;

/// Contract version of `e1` (INTERFACES.md §8): additive changes keep the major version.
pub const CONTRACT: &str = "e1/1";

#[cfg(test)]
mod contract {
    // Compile-time check of the v1 surface: a signature change fails this build, not a caller's.
    use super::e1::{backend_files, Llm, Use, NAME, PROGRAM_GRAMMAR};
    #[test]
    fn e1_v1_signatures() {
        let _: fn(&str, &str, i32, i32, i32) -> Result<Llm, String> = Llm::load;
        let _: fn(&Llm, &str) -> Vec<i32> = Llm::encode;
        let _: fn(&Llm, &str) -> usize = Llm::count;
        let _: for<'a> fn(&'a Llm, i32) -> &'a [u8] = Llm::piece;
        let _: fn(&Llm, &[i32]) -> String = Llm::decode;
        let _: fn(&Llm, i32) -> bool = Llm::is_eog;
        let _: fn(&Llm) -> Vec<u8> = Llm::state;
        let _: fn(&mut Llm, &[u8], &[i32]) -> bool = Llm::set_state;
        let _: fn(&mut Llm, &[i32]) -> bool = Llm::has_snap;
        let _: fn(&mut Llm, &[i32]) -> Result<Use, String> = Llm::feed;
        let _: fn(&mut Llm, &[i32]) -> Result<Vec<u8>, String> = Llm::keep;
        let _: fn(&mut Llm, &[i32], usize, Option<&str>, &mut dyn FnMut(&str) -> bool) -> Result<(String, Use), String> = Llm::generate;
        let _: fn(&str) -> Vec<String> = backend_files;
        let u = Use { prompt: 1, reused: 2, generated: 3, prompt_ms: 4.0, gen_ms: 5.0, conf: 0.5 };
        let fields = |l: &Llm| (l.n_vocab, l.hist.len(), l.snaps.len(), l.total.prompt, l.deadline, l.want_conf);
        let _ = fields;
        assert_eq!((NAME, u.generated, super::CONTRACT), ("e1", 3, "e1/1"));
        // the program grammar compiles to the byte DFA generate() uses
        regex_automata::dfa::dense::DFA::new(PROGRAM_GRAMMAR).unwrap();
    }
}
