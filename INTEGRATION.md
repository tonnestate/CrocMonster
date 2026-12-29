# TC-007 — mechanisms in the production path (2026-12-29)

Architectural basis: [CROCMOA.md](CROCMOA.md), CrocMoA — Mixture of Arts, computation principle Adaptive Algebraic Computing (AAC).
One router (the route order in `src/bin/crocmonster.rs`), one store owner (RustedDuck), no second engine.

| Art (CROCMOA §2, §8) | Owner in code | Where it runs in the product |
|---|---|---|
| Deterministic algorithms | `calc.rs` operation dictionary | route 2, no model |
| Algebraic and symbolic procedures | `formal.rs`, `select.rs`, `compensate.rs`, `symbolic.rs` | routes 1 and 3 |
| Database operations | `sqlexec.rs` (RustedDuck SQL, exact rationals) | every computed value |
| L4 executable capabilities | `pipeline.rs` capability store (template after two checked instances) | route 1, no model |
| L2 semantic evidence, knowledge graph | `knowledge.rs` + `symbol.rs` + `graph.rs` + `atlas.rs` (document segments, sources, lexical addresses) | context stage: retrieval before tokenizing |
| L2 facts with provenance | `memory.rs` | route 5, dictionary, answer reuse |
| Adaptive symbol compression | `context.rs` dictionary substitution (only when it saves tokens, fidelity check); content-addressed segments shared between documents | context stage |
| Neural experts | E1 (`tools/engine.rs`, `tools/e1.rs`) | routes 5 and 6, formalization in 3 |
| L0 active state | E1 state, prefix snapshots, `statecache.rs` | every model call |

Sparsity levels (CROCMOA §7), as far as they run: weight/channel sparsity (`ENG_CH=0.5`), expert activation (top-k MoE, grouped per batch),
symbolic compression (context dictionary), knowledge retrieval (`Knowledge::retrieve`), algebraic dependency elimination (T269 compensation),
data movement (mmap with demand loading, paged expert cache, borrowed MoE columns). Attention sparsity is not used (see below). The effects overlap and
are not multiplied.


Production entry: `src/bin/crocmonster.rs` (`serve`, `ask`), behind Apache `/croc/` as unit `croc-exp`.
The research reports were spot-checked at the primary source before use (marked ✔).

| # | Mechanism | Research source | Implementation | Applicability (assumptions, cost) | Production call path | Status |
|---|---|---|---|---|---|---|
| 1 | Exact counting by defect compensation (XOR-defect identity, primal–dual contraction, local absorption) | PNP-001 T269.1 ✔ (`theory/T269…:15`, PROVED, VERIFIED 300/300), T271.1/271.2 ✔ (`T271…:27,49`) | `src/compensate.rs` | Constraint instances with parity part; exact, so no approximation risk; measured median 0.34 ms vs 42 ms (`select.rs:587`) | route 3 formalization → `formal.rs:461` → `select::count` → `compensate::solve` (`select.rs:589`) ✔ | in production (verified) |
| 2 | Algebraic selection of an exact procedure (Schaefer polymorphisms) | Schaefer/Bulatov–Zhuk (external, cited in `select.rs:1-6`) | `src/select.rs` | Boolean CSP; falls back to budgeted DPLL (`search.rs`, PNP T138) | same as 1 | in production |
| 3 | Exact SQL execution of programs, one query per statement | RustedDuck rev 169d4599 (upstream DB + our exact kernels) | `src/sqlexec.rs` | Rational arithmetic exact (i128/BigNum); 256-node limit per query avoided by per-statement queries | routes 1–3 → `sqlexec::execute` | in production (public check: primes 10–30, 0 model calls) |
| 4 | Verified parameterized programs (templates confirmed by two agreeing formalizations, unit check, guards) | Q10/Q13 (`pipeline.rs:1-14`, `units.rs`) | `src/pipeline.rs` | First instance of a task type costs 2 grammar-constrained calls (m4: 141 s); every later instance of the same skeleton: 0 calls (m3: 0.01 s) | route 1 `Solver::lookup`, route 3 `Solver::answer` | in production; live store adopted from the post-hoc store (adds m3/m4 templates) |
| 5 | Exact symbolic fit for sequences | Q12, PhysalisMe `symbolic.py` method (ported to Rust) | `src/symbolic.rs` → `calc::next_formula` | Integer sequences, degree ≤ 2, exact re-check; a fit is evidence only | route 2 op `next` → `calc.rs:251` | in production |
| 6 | Persistent knowledge: facts with provenance and validity, lexicon, conversation turns, lexical atlas retrieval (spatial map) | RustedDuck version store; hot/warm/cold memory tiers (no separate database service) | `src/memory.rs`, `knowledge.rs`, `atlas.rs`, `graph.rs` | Durable files in one directory; survives restarts | routes 2/4/5 and Wikipedia/Wiktionary retrieval → `Memory::{lexicon,fact,search,add_fact,add_turn}` | in production |
| 7 | Context compilation with the real tokenizer (dedup, selective retrieval, dictionary substitution only when it saves tokens, fidelity check for numbers/instructions) | own context compiler, ported to Rust | `src/context.rs` | Token counts from the E1 tokenizer; substitution kept only with positive saving (`substitution_saved`) | `route` → `context::split_long` + `context::compile` (steps report source → compiled tokens) | in production |
| 8 | Document route: read stated facts without reasoning, exact number grounding (every number of the answer must occur in the supplied text) | TC-007 §5 (c1: 332 s, 424 generated tokens with reasoning) | `crocmonster.rs` route 5 document | Falls back to bounded reasoning only when grounding fails; no correctness loss by construction of the check | `route` after the knowledge store | new (ac4f943) |
| 9 | Persistent inference-state reuse (manifest: weights, tokenizer, tokens, binary, exec args) | Q9-36/38 state cache | `src/statecache.rs` (RustedDuck) | Exact: restored only when the whole manifest matches | `St::block` for instruction blocks | in production |
| 10 | Prefix sharing for a hybrid model: in-memory checkpoints at block boundaries, LRU (CROC_SNAPS, default 6) | Marmot `kv_pool.h:82-88` prefix attach ✔ (MIT), SGLang radix reuse; adapted because recurrent layers cannot be cut back | `tools/e1.rs` `snaps`, `feed` | Restore = one state copy instead of a byte parse; KV is append-only, recurrent state is checkpointed | `Llm::feed`/`keep` | new (ac4f943) |
| 11 | Hybrid-aware state layout: no recurrent buffers on the 10 attention layers | Qwen3.6 hybrid (attention at (il+1)%4==0, `engine.rs:649`) | `engine.rs` `State::new` | Saves 10 × (2 MiB ssm + 96 KiB conv) ≈ 22 MB per state in memory, every snapshot copy and every persisted state file; exact (buffers were never read) | every eval/snapshot/persist | new (ac4f943) |
| 12 | MoE expert grouping (each expert's weights read once per batch) and paged file-backed expert cache with clock eviction | Marmot `moe_ops.c` grouping (same mechanism, already present), vLLM paged memory | `engine.rs` batched eval (`users[e]`), `ECache` (`CROC_ECACHE_MB`) | Prompt batches; cache bounded by the 8 GB slice | every eval | in production (existed before TC-007) |
| 13 | Grammar-constrained decoding as a byte DFA, compiled once per grammar, argmax-first (vocabulary sorted only when the best token violates the grammar) | regex-automata (MIT/Apache) | `tools/e1.rs` `generate` | Same language as the former GBNF | route 3 formalization | new (ac4f943) |
| 14 | Channel sparsity, quantized vdot kernels (AVX2), exact R64 reference | E1-48, Q9-33/39 | `engine.rs` | `ENG_CH=0.5` in deployment | every eval | in production |
| 15 | Retrieval before compression: the supplied text (earlier messages, paragraphs) is stored as a document of paragraph segments with lexical addresses; only the `k`=6 segments nearest to the question, of this document, are tokenized and compiled | CROCMOA §8 L2; existing integrated path `knowledge.rs` | `Knowledge::retrieve` (`src/knowledge.rs`), test `tests/knowledge.rs` `retrieve_returns_only_relevant_segments_of_the_document` | Repeating a document adds no version; segments are shared between documents; fallback: term overlap | context stage for texts > 1600 bytes | in production |
| 16 | Exact answer reuse: a model answer is stored under the digest of every input that determines it (weights, tokenizer, binary, engine/router settings, all messages); greedy decoding makes it exact | evidence bound to an input snapshot (reuse only on full match, never partial) | `memory.rs` `croc_answer`, `crocmonster.rs` memo key | Only routes whose inputs are all in the key (document, model without reasoning, bounded reasoning) | `route` before the model routes | new |
| 17 | Request budget: model calls (CROC_MAX_CALLS, 8) and wall time (CROC_DEADLINE_S, 900 s); exhaustion stops generation and abstains | budget envelope of deterministic task execution | `crocmonster.rs` `Budget` | Never returns a partial answer | `St::ask`, `St::think` | new |
| 18 | Versioned persistent memory: schema version with additive upgrade on open, append-only history of superseded facts | versioned records, upgrade-on-read, supersession | `memory.rs` `migrate`, `croc_fact_hist` | Refuses a store newer than the program | `Memory::open`, `add_fact` | new |
| 19 | Larger prompt chunks (CROC_CHUNK, 512): each chunk reads the routed experts once | MoE grouping (12) | `tools/e1.rs` `eval` | 540-token prompt: 90.0 s vs 116.1 s at 64, identical continuation (n=1 each) | every prompt | new |
| 20 | CPU feature gate for E1: AVX2/FMA/F16C checked at load, the engine is refused instead of executing unsupported instructions | TC-007E §3 | `tools/e1.rs` `Llm::load` | Kernels are AVX2 only; on an SSE2-only CPU the load stops with a clear message instead of an illegal instruction | model load | in production |
| 21 | Borrowed columns in the MoE grouping (generic `rows_n<X: AsRef<[f32]>, Q: AsRef<[u8]>>`, static dispatch) | TC-007E §1/§2 | `tools/engine.rs` | Saves 2 allocations + copies (8 KiB f32 + quantized row) per token, expert, layer and pass; 32-token prefill: logits bitwise identical, 5.05 s vs 5.13 s (no wall-time claim) | every eval | in production |
| 22 | Token pieces in one buffer with offsets, `piece()` returns a borrowed slice | TC-007E §1 | `tools/e1.rs` | One allocation instead of one per vocabulary entry; no allocation per decoded token | load, decode, grammar DFA | in production |

| 23 | Network separated from computation: a network thread parses requests and answers health, UI and key checks; a bounded queue (4) feeds the single compute loop, which uses the engine's persistent 4-thread pool; a full queue answers 503 | TC-007E §4 | `src/bin/crocmonster.rs` `main` | No oversubscription (one compute loop), no lock around the model state; health 0.6 ms while a 298 s request computed | every HTTP request | in production |
Not integrated, with reason (no conjecture treated as proven):
- FWHT rotation (`engine.rs:763`, ENG_ROT): measured 0.95× (E1-36), stays off.
- Low-rank/exact factorization of weights: exact rank of the 35B maps is full (q9_qwen36_runtime.md:574-580); GF(2) low-rank (`linear.rs`) applies to GF(2) programs, not to float weights.
- Paged KV blocks: KV is ~20 KB/token on 10 layers vs ~66 MB recurrent state, so paging KV gives little; the checkpoint mechanism (10) covers the hybrid case.
- T363 H-S-tight, T395 deterministic construction, T312 general union compression: OPEN in PNP-001, not used.
- Fat LTO with one codegen unit: logits bitwise identical, 32-token prefill 5.04 s vs 5.10 s (noise), build 14.5 min vs about 1 min; default release profile stays (`Cargo.toml`).
- Sparse, latent or algebraic attention (CROCMOA §5, §6): needs training or a cheap valid bound on the omitted mass; attention runs on 10 of 40 layers only.
