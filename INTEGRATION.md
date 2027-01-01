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
| Neural experts | E1 (`runtime/src/engine.rs`, `runtime/src/e1.rs`) | routes 5 and 6, formalization in 3 |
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
| 4 | Checked parameterized programs (templates accepted when two formalizations agree at 8 fixed pseudo-random points — evidence, not a proof — plus unit check, guards and SQL/calculator agreement) | Q10/Q13 (`pipeline.rs:1-14`, `units.rs`) | `src/pipeline.rs` | First instance of a task type costs 2 grammar-constrained calls (m4: 141 s); every later instance of the same skeleton: 0 calls (m3: 0.01 s) | route 1 `Solver::lookup`, route 3 `Solver::answer` | in production; live store adopted from the post-hoc store (adds m3/m4 templates) |
| 5 | Exact symbolic fit for sequences | Q12, PhysalisMe `symbolic.py` method (ported to Rust) | `src/symbolic.rs` → `calc::next_formula` | Integer sequences, degree ≤ 2, exact re-check; a fit is evidence only | route 2 op `next` → `calc.rs:251` | in production |
| 6 | Persistent knowledge: facts with provenance and validity, lexicon, conversation turns, lexical atlas retrieval (spatial map) | RustedDuck version store; hot/warm/cold memory tiers (no separate database service) | `src/memory.rs`, `knowledge.rs`, `atlas.rs`, `graph.rs` | Durable files in one directory; survives restarts | routes 2/4/5 and Wikipedia/Wiktionary retrieval → `Memory::{lexicon,fact,search,add_fact,add_turn}` | in production |
| 7 | Context compilation with the real tokenizer (dedup, selective retrieval, dictionary substitution only when it saves tokens, fidelity check for numbers/instructions) | own context compiler, ported to Rust | `src/context.rs` | Token counts from the E1 tokenizer; substitution kept only with positive saving (`substitution_saved`) | `route` → `context::split_long` + `context::compile` (steps report source → compiled tokens) | in production |
| 8 | Document route: read stated facts without reasoning, exact number grounding (every number of the answer must occur in the supplied text) | TC-007 §5 (c1: 332 s, 424 generated tokens with reasoning) | `crocmonster.rs` route 5 document | Falls back to bounded reasoning only when grounding fails; no correctness loss by construction of the check | `route` after the knowledge store | new (ac4f943) |
| 9 | Persistent inference-state reuse (manifest: weights, tokenizer, tokens, binary, exec args) | Q9-36/38 state cache | `src/statecache.rs` (RustedDuck) | Exact: restored only when the whole manifest matches | `St::block` for instruction blocks | in production |
| 10 | Prefix sharing for a hybrid model: in-memory checkpoints at block boundaries, LRU (CROC_SNAPS, default 6) | Marmot `kv_pool.h:82-88` prefix attach ✔ (MIT), SGLang radix reuse; adapted because recurrent layers cannot be cut back | `runtime/src/e1.rs` `snaps`, `feed` | Restore = one state copy instead of a byte parse; KV is append-only, recurrent state is checkpointed | `Llm::feed`/`keep` | new (ac4f943) |
| 11 | Hybrid-aware state layout: no recurrent buffers on the 10 attention layers | Qwen3.6 hybrid (attention at (il+1)%4==0, `engine.rs:649`) | `engine.rs` `State::new` | Saves 10 × (2 MiB ssm + 96 KiB conv) ≈ 22 MB per state in memory, every snapshot copy and every persisted state file; exact (buffers were never read) | every eval/snapshot/persist | new (ac4f943) |
| 12 | MoE expert grouping (each expert's weights read once per batch) and paged file-backed expert cache with clock eviction | Marmot `moe_ops.c` grouping (same mechanism, already present), vLLM paged memory | `engine.rs` batched eval (`users[e]`), `ECache` (`CROC_ECACHE_MB`) | Prompt batches; cache bounded by the 8 GB slice | every eval | in production (existed before TC-007) |
| 13 | Grammar-constrained decoding as a byte DFA, compiled once per grammar, argmax-first (vocabulary sorted only when the best token violates the grammar) | regex-automata (MIT/Apache) | `runtime/src/e1.rs` `generate` | Same language as the former GBNF | route 3 formalization | new (ac4f943) |
| 14 | Channel sparsity, quantized vdot kernels (AVX2), exact R64 reference | E1-48, Q9-33/39 | `engine.rs` | `ENG_CH=0.5` in deployment | every eval | in production |
| 15 | Retrieval before compression: the supplied text (earlier messages, paragraphs) is stored as a document of paragraph segments with lexical addresses; only the `k`=6 segments nearest to the question, of this document, are tokenized and compiled | CROCMOA §8 L2; existing integrated path `knowledge.rs` | `Knowledge::retrieve` (`src/knowledge.rs`), test `tests/knowledge.rs` `retrieve_returns_only_relevant_segments_of_the_document` | Repeating a document adds no version; segments are shared between documents; fallback: term overlap | context stage for texts > 1600 bytes | in production |
| 16 | Exact answer reuse: a model answer is stored under the digest of every input that determines it (weights, tokenizer, binary, engine/router settings, all messages); greedy decoding makes it exact | evidence bound to an input snapshot (reuse only on full match, never partial) | `memory.rs` `croc_answer`, `crocmonster.rs` memo key | Only routes whose inputs are all in the key (document, model without reasoning, bounded reasoning) | `route` before the model routes | new |
| 17 | Request budget: model calls (CROC_MAX_CALLS, 8) and wall time (CROC_DEADLINE_S, 900 s); exhaustion stops generation and abstains | budget envelope of deterministic task execution | `crocmonster.rs` `Budget` | Never returns a partial answer | `St::ask`, `St::think` | new |
| 18 | Versioned persistent memory: schema version with additive upgrade on open, append-only history of superseded facts | versioned records, upgrade-on-read, supersession | `memory.rs` `migrate`, `croc_fact_hist` | Refuses a store newer than the program | `Memory::open`, `add_fact` | new |
| 19 | Larger prompt chunks (CROC_CHUNK, 512): each chunk reads the routed experts once | MoE grouping (12) | `runtime/src/e1.rs` `eval` | 540-token prompt: 90.0 s vs 116.1 s at 64, identical continuation (n=1 each) | every prompt | new |
| 20 | Instruction-set dispatch for E1: AVX2/FMA/F16C kernels where the CPU has them, bit-identical SSE2-level scalar kernels otherwise (8-lane emulation of the integer dot products, correctly rounded `mul_add`, same summation order, software f16 rounding); `ENG_SSE2=1` forces them | TC-007E §3 | `runtime/src/vdot.rs` `dispatch!`, `runtime/src/engine.rs` `dotg`/`madg`/`axpy_iq4` | 32-token prefill, all 40 layer outputs: bitwise identical to the AVX2 run; 69.3 s vs 19.0 s (n=1). Unit tests compare every kernel on random blocks and f16 rounding on 200k values | model load, every eval | in production |
| 21 | Borrowed columns in the MoE grouping (generic `rows_n<X: AsRef<[f32]>, Q: AsRef<[u8]>>`, static dispatch) | TC-007E §1/§2 | `runtime/src/engine.rs` | Saves 2 allocations + copies (8 KiB f32 + quantized row) per token, expert, layer and pass; 32-token prefill: logits bitwise identical, 5.05 s vs 5.13 s (no wall-time claim) | every eval | in production |
| 22 | Token pieces in one buffer with offsets, `piece()` returns a borrowed slice | TC-007E §1 | `runtime/src/e1.rs` | One allocation instead of one per vocabulary entry; no allocation per decoded token | load, decode, grammar DFA | in production |
| 23 | Network separated from computation: a network thread parses requests and answers health, UI and key checks; a bounded queue (4) feeds the single compute loop, which uses the engine's persistent 4-thread pool; a full queue answers 503 | TC-007E §4 | `src/bin/crocmonster.rs` `main` | No oversubscription (one compute loop), no lock around the model state; health 0.6 ms while a 298 s request computed | every HTTP request | in production |
| 24 | Dictionary route before any model: synonyms, antonyms, definitions, translations and word forms from local lexical tables (`croc_lex`, `croc_set` in the memory store); a missing entry is fetched once from Wiktionary and stored with its source; no entry = explicit "no entry", no guess | CROCMOA adaptive symbol tables; TC-007 item 1 | `src/lexicon.rs`, `src/memory.rs` `lex`/`add_lex`/`import_sets`, `crocmonster.rs` `St::dictionary` | 12 dictionary questions without a model (CLI, fresh data dir): 0 model calls, about 0.3–2 s each incl. first fetch; 48,675 synonym sets imported (`import-lexicon`) | route 3 (before formalization) | in production |
| 25 | Lazy, optional model: the engine loads on its first neural use (`CROC_PRELOAD=1` loads at start); without weights every non-neural route answers and neural routes say so | TC-007 item 2 | `crocmonster.rs` `LazyLlm` | Server ready in 1.8 s with 60 MB RSS; math, learned programs and dictionary answered without loading the model | start, every request | in production |
| 26 | One integer gcd (`calc::gcd`) instead of three copies; symbolic fitting solves its k×k systems with RustedDuck's checked fraction-free solver (`tensor::solve_exact_linear`, reduced, verified against the system) instead of an unchecked i128 determinant | TC-007 item 4, TC-007E §6 | `src/calc.rs`, `src/symbolic.rs` `fit`, `src/sqlexec.rs` | Overflow now declines a candidate instead of wrapping; all unit tests unchanged | formula fitting, SQL lcm | in production |
| 27 | Reworded tasks reuse confirmed programs: cosmetic variants (case, spacing, final punctuation) hit the stored program directly; a reworded skeleton with the same slot count and unit word after each number and content-word overlap ≥ 1/2 offers its confirmed program as a candidate, accepted only if one fresh formalization agrees with it on 8 fixed pseudo-random points (evidence, not a proof of equivalence) and SQL and calculator agree | TC-007 item 6; extends 4 | `src/pipeline.rs` `canon`, `near`, `confirm` | Unit test: cosmetic variant 0 calls, reworded 1 call instead of 2, then 0; swapped roles fall back to the two-call path | route 4 | in production |

| 28 | Native intent recognition in the selector (route 2, before the operation dictionary): intent grammars from `croc_intent` compiled into one minimized multi-pattern DFA (all matches, anchored on the whole normalized request, as RE2::Set; Snips-style placeholders for numbers, stop/politeness words dropped); final weights per pattern, tie = ambiguity question; typed slots (numbers in order, free text after a prefix); explicit slot contracts (`args`, `int`, `nonzero`, `le`, `span`, `max`) before any execution; program intents run in RustedDuck SQL and must equal the calculator; synonym tables map unknown words to grammar words; a follow-up that only changes numbers inherits the previous request's intent; verified forms reused from `croc_intent_map`; nearest example (word overlap) only proposes a wording, never executes | TC-007 continuation 2; RE2::Set, Snips NLU deterministic parser (patterns, not code) | `src/intent.rs`, `src/memory.rs` (schema 4), `crocmonster.rs` `St::intent` | Production path, short bounded checks (CLI `ask`, HTTP API of the running server, full 48,675-set thesaurus): 20 previously unseen German/English paraphrases answered by intents incl. synonym-mapped verbs ("errechne", "kalkuliere" → "berechne"); "Mittel" asked back as ambiguous; contracts stopped "30 bis 10" and "durch 0"; compound requests ("… und wie viele davon …", "12 plus 3 mal 2"), "Wie spät ist es?" and jokes fell through to the later tiers; nearest-example proposals never executed; follow-ups resolved from the previous user message; every case 0 model calls, model not loaded (76 MB RSS). Two defects found and fixed on the way: synonym sets were read as one string; "mal" was dropped as a particle between numbers | every request | in production |
| 29 | Exact template equivalence in the rational fragment: both templates expanded to normal form num/den over Q (checked i128) and compared by `n1*d2 == n2*d1`; a proved difference rejects even when the sample points agree; outside the fragment (functions, counts, comparisons) only the 8-point agreement remains, stored as "evidence, not a proof" | TC-007 item 6; formal polynomial identity (cf. PNP T366 §6: cube test equals formal PIT only for multilinear polynomials, so the normal form is used, not the cube) | `src/exact.rs`, `src/pipeline.rs` `agrees` | Unit tests: 6 identities/differences decided, functions left undecided; the evidence text of each stored capability names which kind holds | route 3 acceptance, reworded reuse | in production |
| 30 | Knowledge hierarchy L0–L4 over the existing RustedDuck stores, reported per answer (`level` in the API result) and per store (`crocmonster levels`) | CROCMOA §8 | `crocmonster.rs` `level_of`, `levels` | see the level table below | every answer | in production |
| 31 | Typed composition of word problems (route 2, after intents): numbers take their unit (units.rs table, exact scales), counted nouns become dimensions, "pro/je" rates, "N X kosten M Euro" prices, "N und M" compound amounts, signed sums by cue words, percent factors and compound interest; the answer is the product of all groups with exponents ±1 whose unit equals the asked unit; executed only when exactly one well-typed reading exists, as RustedDuck SQL = calculator, with `units::check` not Inconsistent; several readings are reported (no model) or left to formalization | TC-007F item 1, TC-007G item 4; Kennedy dimension types (already in units.rs) | `src/word.rs`, `crocmonster.rs` route 2 | Unit tests: 14 problems composed, 5 declined; 8 unseen problems checked by CLI, 6 composed first time, 2 after fixes (rate target "in Meter pro Minute", one-group sums); on croc-exp: Lastwagen 200 km, Becken 30 min (formerly a formalization case), Brötchen 5 Euro, each 0 model calls, 0.0–0.3 s | ordinary word problems | in production |
| 32 | Domain-aware exact equivalence: every divisor met while normalizing gives a condition p ≠ 0; equal rational functions with equal written conditions = Exact, otherwise Conditional (equal wherever all conditions hold; conditions written by one side only = singularity removed or introduced; slots that cancel from the value but restrict the domain listed); different functions = Different (proof); outside the fragment = Unknown, where only the 8-point evidence remains; a contract `nonzero $k` discharges the condition $k ≠ 0 | TC-007F item 2 | `src/exact.rs` `decide`, `src/pipeline.rs` `agrees` | Unit tests: (x²−y²)/(x−y) vs x+y Conditional (x−y ≠ 0 only in A), x·y/y vs x Conditional (slot 1 domain-only) and Exact under `nonzero $1`, x/y vs y/x Different, /0 and functions Unknown | template acceptance, reworded reuse | in production |
| 33 | Minimal linear recurrence (rank reduction; since 2026-12-29 no own solver, the shared RustedDuck kernel of row 43): minimal order r, fitted on 2r terms, confirmed on every further term (≥ 1), integer next term; after polynomial fit and constant ratio, in calculator and SQL | TC-007F item 3; PNP-001 STRUCTURAL:715 (Hankel rank = minimal linear representation, used as a statement, nothing reopened) | `src/calc.rs` `next_recurrence`, `src/sqlexec.rs` | Fibonacci → 13, 2^n−1 → 63, Lucas → 29/18, unchanged ratio/polynomial cases; on croc-exp "Wie geht die Folge 1, 1, 2, 3, 5, 8 weiter?" → 13, 0 calls | `next` intent | in production |
| 34 | Content-addressed state blocks: a persisted state is a recipe of blake3 blocks (content-defined chunking, 16–256 KiB), blocks shared between states and re-hashed on load; admission only above CROC_STATE_MIN_MS (default 1000 ms) of compute; eviction by lowest recompute cost then age, at most KEEP recipes and CROC_STATE_MB (default 1024) of unique blocks; unreferenced blocks and stray `cm-*.state` files removed Live (croc-exp, 2026-12-29, after fix 42a): process 1 computed two instruction blocks (45 s, 44 s) and persisted them as recipes of 828 and 830 blocks, the second writing 74.2 of 78.1 MB (34 blocks shared); the two oldest unmeasured legacy files were evicted. After a restart, process 2 restored both from disk in 136 and 145 ms (blake3-verified) and answered in 31 s instead of 126 s. *Storage and recompute* saving only: peak RSS 6.13 / 5.93 GB, because in-memory snapshots stay full states; KV (≈ 40 KB per token over 10 layers) would be shareable in memory, the ≈ 66 MB recurrent part is not. | TC-007G items 1, 7 | `src/statecache.rs` `store`/`load`/`prune`, `St::block` | Measured on the 4 state files of croc-exp: 309.1 MB as files, 150.7 MB as blocks (two byte-identical pairs: same prefix recorded again after a binary change; 3.9 MB shared between the two different states); every file restored bitwise; store 0.19–0.33 s, load+verify 0.16–0.18 s per 76 MB state. The in-memory checkpoints (row 10) stay full states: their recurrent part (≈ 66 MB) differs per position and cannot be shared, the shareable KV part is ≈ 20 KB/token | instruction blocks | in production |
| 35 | Source-aware retrieval: the document filter runs inside the nearest search (`View::near_in`), replacing the global 4k over-fetch followed by filtering | TC-007G item 5 | `src/knowledge.rs` | New test: 40 closer segments of another document; the former code returned too few segments (test fails on it), the new one k segments of the requested document | document route | in production |
| 36 | BPE encoder: merges on byte ranges of one buffer with one lookup key buffer (no per-pair allocation), one pass for special tokens; the former encoder kept as `encode_ref` | TC-007G item 3; tiktoken / rust-gems bpe (pattern only: allocation-free merge loop; their linear-time encoder needs a different vocabulary format) | `runtime/src/tok.rs` | 218,425 tokens (all repository documents + sources, with chat specials): ids identical to the reference; 712 ms → 357 ms (2.0×). Effect per request is small (a 540-token prompt ≈ 1 ms) | every model call | in production |
| 37 | Neural dependency analysis (investigated): already exact eliminations are the output head only for the last prefill token, unread unselected experts, prefix checkpoints; forced-token skipping under the program grammar gives nothing, because `[^;\n]+` admits almost every token at every position | TC-007G item 8 | `runtime/src/e1.rs` `PROGRAM_GRAMMAR`, `engine.rs` `eval_x` | by inspection of the grammar, no run | — | investigated, no change |
| 38 | Nested and mixed word problems: when no single product has the asked unit, a signed sum of products over a set partition of the quantity groups (subtracted iff all its groups carry a sign cue, at least one added, unique value required); single-number unit conversions; English requests (units, cues, "how many/much/long/far/fast"); text decimals kept as written so the unit check matches them | TC-007F/G item 1 | `src/word.rs` (`composes_ordinary_word_problems`: Hefte 14, Kino 205, 2,5 h = 150 min, train 240 km, apples 14/3), `src/units.rs` |
| 39 | RustedDuck dependency audit: pin 169d4599 = origin/main = newest commit of every branch; the only newer source is uncommitted `ExecutionLearner` work in the main checkout (timing-ordered choice between two exact factor plans, on base eae42d8c, 731 lines behind the pin in the touched files): not adopted, left untouched. Correction 2026-12-29: the pinned `src/observable.rs` already held certified Krylov closure and reduced polynomial powering (PNP-001 T133); the earlier statement that RustedDuck had no recurrence solver was wrong and was checked only against `tensor.rs`. Pin moved to b11f59a0 (row 43) | TC-007G | `Cargo.toml`, `Cargo.lock` |
| 40 | Conditional memory for the intent proposal (`suggest`): example words get deterministic FNV addresses in RustedDuck `SparseIndex`; rows with a different slot count are excluded before scoring (`search_filtered`); candidates are re-scored exactly (shared/example words ≥ 1/2 in integers), so an address collision can only widen the candidate set. A proposal never executes | TC-007G item 2 (Engram) | `src/intent.rs` |
| 41 | Grouped-query attention sharing: each F16 K/V row is read once per KV head for its 8 query heads (8× fewer K/V passes); every output gets the same f32 operations in the same order, so the result is bitwise equal to the per-head loop | TC-007G item 5 | `runtime/src/engine.rs` `gqa_attend`, test `gqa_sharing_is_bitwise_identical` |
| 42 | Two defects found in the live check and fixed at the shared function: (a) eviction treated rows without a measured cost as the most expensive, so a freshly persisted recipe (52 s) was evicted at once and its blocks collected; unmeasured rows now go first; (b) the candidate pool admitted templates without an operation and let a repeat of the *same* request (same text numbers, deterministic decoding, hence the same output) confirm a template; candidates must now compute and a pool entry of an earlier identical instance never confirms. Two stored echo templates `answer=$0` (one answered "Erkläre in einem Satz, was ein Primzahlzwilling ist." with 1) were retired: kept under `<class>-retired`, domain `retired`, reason in the evidence; nothing deleted | live check 2026-12-29 | `src/statecache.rs` (`measured_recipe_outlives_unmeasured_rows`), `src/pipeline.rs` (`asking_the_same_instance_again_confirms_nothing`, ignored `audit_templates_without_operation`), `src/symbolic.rs` `retire_text`; both tests fail on the previous code |
| 43 | Shared exact recurrence kernel: RustedDuck `observable::ScalarRecurrence` (b11f59a0, on origin/main, no branch). `fit` finds the minimal recurrence of a scalar sequence by Berlekamp–Massey over Q and confirms every observation (origin `Fitted{observations}`: a hypothesis from finite data); `from_transition` reads it off a certified Krylov closure of l^T M^k s (origin `Certified`); `term` evaluates any index through the existing reduced polynomial powering x^k mod the closure polynomial. CrocMonster `next_recurrence` now only converts the coefficients for the SQL lowering | Owner 2026-12-29; PNP-001 T66 (`hankel_bm.py`: BM, Bostan–Mori), T133 (Krylov closure, reduced powering; `PNP_TONN_T133_KrylovMod.lean`), T395; BSD `lcert.rs`, `fibmod.rs` (patterns; finite-field arithmetic not needed, the inputs are exact integers over Q) | RustedDuck `src/observable.rs`; `src/calc.rs` | RustedDuck: Fibonacci, Lucas, ratio, squares (order 3), F_90 = 4660046610375530309, budget exhaustion, certified Fibonacci matrix agreeing with the fitted sequence at n = 0, 7, 40; existing observable tests 13/13; CrocMonster calc tests unchanged plus the lowering shape ([1,3,7,15,31] → (3,−2)/1, 63) | `next` intent | in production after restart |
| 44 | Semantic audit of stored capabilities: each stored skeleton is instantiated with its guard values (or fresh primes) and judged against an independent reading, not against agreement between formalizations: `conflict` (no value, no operation, inconsistent units, or the independent word-problem solver gives another value), `not-a-quantity` (explain/describe/why requests), `independent` (solver agrees), `formalization-only` (no independent reading; rests on agreement evidence alone) | Owner 2026-12-29 item 5 | `src/pipeline.rs` `audit`, `retire`; `src/symbolic.rs` `retire_one`, `count`; `src/memory.rs` `user_texts`; ignored test `audit_semantics` | Live store (copy, croc-exp stopped): 23 templates (46 rows incl. normal forms); source text known for 5 (31 user texts in conversation memory): 0 conflict, 0 not-a-quantity, 0 independent, 5 formalization-only; the other 18 are stored by hash only and were covered by the structural check (operation required, row 42) but not semantically. Earlier the same day the two operation-free templates had been retired (kept as `-retired`). Validity of these 23 is therefore not established, only not contradicted | audit tool | run by hand |
| 45 | Verified capabilities vs candidates: a template confirmed by agreeing formalizations is stored as `crocformal-candidate` unless this task has an independent reading with the same value (typed word composition, unit-consistent, executed in RustedDuck); only `crocformal` (verified) is reused without a model call, and only while its applicability conditions hold (guards, slot count, unit consistency). A candidate is promoted when an independent procedure computes the same value: the typed word reading at lookup, a native intent program or the typed word route in the server (`validate_with`), or the semantic audit. Each template has a record: original task, parameter contract (slots, guards, unit signature), validation evidence, status. The knowledge graph holds facts, not arithmetic readings, so it validates none of these templates | Owner 2026-12-29 | `src/pipeline.rs` (`lookup`, `confirm`, `store`, `record`, `validate_with`), `src/symbolic.rs` `move_domain`, `src/bin/crocmonster.rs` | Tests: old rows become candidates once and are kept, a typed reading promotes on next use; agreement alone stays candidate (model asked again); a typed-readable task (cinema 12×20) is verified at once and reused without a model; candidates survive a restart; full suite 95/13/1. Live store (croc-exp stopped, backup `capstore_e1.backup-2026-12-29`): 46 rows = 23 templates, all candidates, 4 records with original task; 0 verified | capability reuse | binary built, in production at next start |
| 46 | TC-008 product completion. Route order in `route()`: stored answer (memo, key = weights, tokenizer, binary, settings, messages) first, then verified capability, exact expression (`expression()`, arithmetic only, RustedDuck), native intents, typed word problem, operation dictionary, dictionary; formalization is skipped for inputs over 2400 bytes and when stored facts already match; knowledge store and web retrieval answer extractively when no weights are present; web retrieval runs before the probe; budget 5 model calls / 300 s. Context: retrieved document segments reach the model also below the compile budget; `Knowledge::retrieve` ranks segments by the question's terms weighted by their rarity in the document (idf), lexical-atlas neighbours fill the rest (test `retrieves_the_section_with_the_asked_fact`). Area and volume units (m², m³) for the typed word composition. (Validation by dimensional analysis and by one of several readings was added here and withdrawn in row 47.) Package: `install.sh` builds and installs the binary, initializes the data dir and stores (`crocmonster levels`), provisions the supported weights with sha256 check (`CROC_WEIGHTS`), writes `config.env` once. Bounded acceptance on 4 vCPU / 8 GB through the HTTP API: `evidence/tc008-acceptance.tsv`. | product |
| 47 | TC-008A correction of semantic capability verification (`pipeline.rs` `independent`): only the typed word composition with exactly one well-typed reading and the same value confirms a template. Dimensional consistency alone and agreement with one of several readings do not establish what a task means; such templates stay candidates. Templates promoted on that evidence are reclassified once (schema marker `#capability-schema-3`; payload, record and original evidence kept, note appended); `crocmonster levels` now opens the solver so `install.sh` runs the migrations. Tests: `dimensionally_consistent_but_wrong_programs_stay_candidates`, `one_of_several_readings_is_no_confirmation`, `weakly_promoted_capabilities_are_reclassified_with_their_evidence`. | correction |

Knowledge hierarchy (CROCMOA §8; logical levels over existing stores, no extra database):

| Level | Store (RustedDuck) | Retrieval | Provenance / versioning | Promotion | Eviction | Fallback |
|---|---|---|---|---|---|---|
| L4 executable capabilities | `croc_capability` (templates, cosmetic and reword keys, candidates), `croc_intent`, `croc_intent_map`, operation rows of `croc_lexicon` | skeleton key, intent DFA, verified form | evidence text per template (proved / evidence), intent seed digest in `croc_meta` | candidate → template after two agreeing formalizations; form → intent after a contract-checked execution | candidates: newest 8 per skeleton; reword index: newest 256 | next route |
| L3 algebraic identities | exact polynomial fit (`symbolic::fit` via `next`), `exact::same` normal forms, symbolic formulas in `croc_capability` | per request | exact (no tolerance) | identity proved by `exact::same` is recorded in the template evidence | — | L4 formalization |
| L2 semantic evidence | `croc_fact` (+ append-only `croc_fact_hist`), `croc_lex`, `croc_set`, `croc_answer`, `croc_turn`, knowledge store | lexical atlas (Morton), exact keys | source + URL + fetch time, validity window, superseded versions kept | Wikipedia/Wiktionary fetch → stored fact/relation | facts expire (`valid_until`) | model routes |
| L1 compressed context | context dictionary (`croc_lexicon` abbreviations), document segments (`Knowledge::retrieve`) | k = 6 nearest segments | content-addressed by text digest | — | per request | full context |
| L0 active tokens and states | engine KV/recurrent state, persisted states (`statecache`) | prefix key | weights + binary digest | answer memo (L2) | state cache budget | recomputation |

Seven sparsity levels (CROCMOA §7; effects overlap and are not multiplied):

| Level | Where | What is skipped | Accounted as |
|---|---|---|---|
| Weights | `runtime/src/engine.rs` quantized kernels, channel selection `ENG_CH=0.5` (row 14) | non-selected channels of routed experts (approximation, measured in E1-46); exact low rank: none, the maps have full exact rank (Q9-4: blk.20 effective rank 1870/2048, no low-rank expert), so a verified factorization would not be exact | measured (row 14) |
| Experts | MoE routing, grouping per chunk (rows 12, 19, 21) | non-selected experts are never read | measured wall time (row 19) |
| Attention | hybrid model: attention on 10 of 40 layers; state reuse = prefix checkpoints (rows 9, 10) and content-addressed persisted states (row 34); the recurrent states (30 layers) can only be restored at checkpoints, the KV of the 10 attention layers could be cut at any position | recomputation of shared prefixes; duplicate state bytes on disk | restored prefixes counted per call; disk 309 → 151 MB measured (row 34) |
| Symbols | intent normalization (row 28), typed word-problem programs (row 31), synonym sets stored once per set (`croc_set`), context substitution only where it saves tokens | repeated text and tokens | counted rows / tokens |
| Knowledge retrieval | `Knowledge::retrieve` k = 6 within the document (row 35), `Memory::search` | unselected segments are never tokenized | counted segments |
| Algebraic dependencies | unused stages removed before execution (`Program::live`), GF(2) contraction (`compensate.rs`, PNP T269/T271), projected factor elimination (`constraint.rs`), exact identity with domains (rows 29, 32), minimal recurrence by Hankel rank (row 33) | dead stages, enumerated assignments | counted work (`formal::Work`) |
| Physical data movement | mmap with fadvise, expert cache (`CROC_ECACHE_MB`), borrowed columns (row 21), state cache with shared blocks (row 34), allocation-free BPE (row 36) | copies and re-reads | estimated copies (row 21), not runtime |

Frontier projects (TC-007G), classified per mechanism, not per project (READMEs of Engram, DeepInfer, DeepSpec, 3FS checked 2026-12-29; corrected 2026-12-29: a project is never rejected because some of its mechanisms need training). Adopted: content addressing of immutable blocks (3FS reviewed: chunk engine with CRAQ replication, no content addressing in its README → row 34), allocation-free BPE merging (tiktoken, rust-gems `bpe` → row 36), typed tool/program composition (harmony channels, skills → rows 28, 31), Engram's conditional memory as deterministic hashed lookup without its trained embeddings (word addresses into RustedDuck `SparseIndex`, eligibility gated by the slot contract before scoring → row 40), grouped-query K/V sharing in the attention kernel (the shared-KV idea behind GQA/MLA kernels such as FlashMLA, applied to Qwen's GQA layout → row 41). Already present: expert grouping per batch (DeepGEMM grouped GEMM, row 12), prefix-state reuse (rows 9, 10). Architecture-independent DeepInfer mechanisms need no new weights: batch-invariant inference is what E1 already guarantees (bitwise-identical rows across batch sizes, R64 reference, CROC_FA_TILE_MIN=1), bounded sliding-window replay concerns SWA layers that Qwen3.6 does not have (its recurrent layers are restored by checkpoints instead), structured outputs = the program grammar (`PROGRAM_GRAMMAR`), asynchronous scheduling = the network thread in `serve`. Model-specific parts, not adopted: DeepInfer's DSpark drafts and DeepSpec (draft-model training; speculative decoding was measured earlier, Q9-41/42, and no materially different algorithm with a cost case on this CPU is offered), Engram's embedding tables fused into hidden states (pretraining), FlashMLA's latent KV format (DeepSeek weights), sparse_attention fixed patterns (trained with the pattern), gpt-oss / grok-1 weights, circuit-tracer transcoders.

Reviewed and not adopted (no gap in the existing stack, or a new runtime would be needed): RustFST/OpenFst/OpenGrm (the one-DFA multi-pattern recognizer with final weights covers the grammars; weighted composition not needed yet), Rust `fst` (lexicon equality lookups in RustedDuck measured at 4.8 ms), LevelDB/Bloom filters (RustedDuck already has a durable WAL + checkpoint store with zone-map pruning; no measured lookup bottleneck), SLING (archived, neural parser), ScaNN and MobileBERT (vector or neural runtime; the LLM stays the last tier).

How effects are stated: *allocation reduction* = counted from the code path (rows 21, 22); *avoided copies* = estimated from sizes × counts, not measured; *runtime* = measured wall time with n and identical output, reported only where measured (rows 19, 20, 23). An allocation or copy saving is never reported as a speed-up.

Not integrated, with reason (no conjecture treated as proven):
- FWHT rotation (`engine.rs:763`, ENG_ROT): measured 0.95× (E1-36), stays off.
- Structured exact factorization of weights (corrected 2026-12-29: full matrix rank, q9_qwen36_runtime.md:574-580, does not exclude tensor-train, Kronecker or block structure, since TT rank depends on the tensorization and axis order, PNP-001 V16 §9.27, T266). Checked once with RustedDuck's certified `TensorTrain::try_compress` on the integer codes ls·(±grid) that the IQ3_S kernel sums: 64 tiles (32 rows × one 32-weight sub-block, blk.20 gate/up experts) in four orders ([32,32], [4,8,4,8], interleaved [4,4,8,8] and [8,8,4,4]): 0 certified trains with fewer than 1024 cells; positive control (rank-2 tile) compresses to ranks [1,2,1] (`tests/tt_weights.rs`). Scope: this layer, tile shape and these orders; no claim for other tensorizations or models; the test reruns in seconds. Exact counting (`count[..]{..}`) already contracts in RustedDuck's elimination (`evaluate_projected`), which covers the TT count MI-8, so a TT path there would duplicate it. GF(2) low rank (`linear.rs`) applies to GF(2) programs.
- Paged KV blocks: KV is ~20 KB/token on 10 layers vs ~66 MB recurrent state, so paging KV gives little; the checkpoint mechanism (10) covers the hybrid case.
- T363 H-S-tight, T395 deterministic construction, T312 general union compression: OPEN in PNP-001, not used.
- Fat LTO with one codegen unit: logits bitwise identical, 32-token prefill 5.04 s vs 5.10 s (noise), build 14.5 min vs about 1 min; default release profile stays (`Cargo.toml`).
- Sparse or latent attention that omits keys (CROCMOA §5, §6): needs training or a certified bound on the omitted mass. Exact underflow skipping (exp(s−m) = 0 in f32) is bitwise safe only with care for −0 and fires only at score gaps above ~104, so it is not built; the certified exact restructuring (row 41) is.


TC-008 acceptance (isolated product instance, 4 vCPU, MemoryMax 8 GB, through the HTTP API, one run per case). Raw rows:
`evidence/tc008-acceptance.tsv` (unchanged; the original is in the private run directory). The runs were made while defects
found by the acceptance were being fixed, so they come from five successive builds. Builds 1–4 are uncommitted working-tree
states of TC-008; their binary hashes were not recorded. Build 5 is commit 40d558f. No case was repeated on the final binary.

| Build | Change before the run | Cases run |
|---|---|---|
| 1 | TC-008 route order, package | math, intent, recurrence, word, dictionary, remember, capability_learn, knowledge_fetch, recall_after_restart, capability_reuse, knowledge_store, neural |
| 2 | sentence-initial article exempt in dimensional validation | capability_reuse_validated, capability_reuse_verified, dictionary_meaning, context_document (1st) |
| 3 | long inputs skip formalization | context_document (2nd), neural_final, memo_repeat, nomodel_knowledge_store, nomodel_web, nomodel_math |
| 4 | retrieved segments reach the model below the compile budget | context_document_final |
| 5 = 40d558f | idf term ranking in `Knowledge::retrieve` | context_document_retrieval |

Successful measurements (correct answer):

| Case | Build | Answer | Route | Model calls | Prompt / generated tokens | Wall | CPU | Peak RSS |
|---|---|---|---|---|---|---|---|---|
| exact arithmetic (3/4+5/6)·12 | 1 | 19 | exact expression | 0 | 0 / 0 | 7 ms | 0 s | 36 MB |
| primes between 10 and 50 | 1 | 11 | intent | 0 | 0 / 0 | 0.20 s | 0.20 s | 36 MB |
| next term of a sequence | 1 | 18 | intent next | 0 | 0 / 0 | 8 ms | 0 s | 36 MB |
| word problem (cinema seats) | 1 | 240 | typed word problem | 0 | 0 / 0 | 6 ms | 0 s | 36 MB |
| dictionary synonym | 1 | abstains (no synonym section in Wiktionary) | dictionary | 0 | 0 / 0 | 0.21 s | 0.02 s | 36 MB |
| dictionary meaning | 2 | meanings | dictionary | 0 | 0 / 0 | 0.17 s | 0.17 s | 37 MB |
| remember, then recall after service restart | 1 | fact recalled | intent | 0 | 0 / 0 | 17 ms / 0.16 s | 0.01 / 0.15 s | 36 MB |
| new task type (room walls) | 1 | 60 | formalization | 2 | 80 / 64 | 176 s | 503 s | 6981 MB |
| knowledge question, fetched | 1 | correct, source stored | web retrieval | 1 | 113 / 26 | 37 s | 111 s | 6981 MB |
| knowledge question, stored | 1 | correct | knowledge store | 1 | 113 / 26 | 35 s | 112 s | 6888 MB |
| free text | 1 / 3 | suitable sentence | bounded reasoning | 3 | 87 / 474 | 248 s / 285 s | 749 / 782 s | 6930 MB |
| identical repeat of the free text | 3 | same answer | memo | 0 | 0 / 0 | 8 ms | 0 s | (model resident) |
| document of 30 sections, one fact | 5 | 42 | document | 1 | 345 / 2 | 66 s | 202 s | 6775 MB |
| instance without weights: knowledge, web, arithmetic | 3 | extractive answers, 19 | knowledge / exact | 0 | 0 / 0 | 13 ms – 0.68 s | ≤ 0.18 s | 19 MB |

Withdrawn as evidence of verified reuse: capability_reuse (build 1, 24, two model calls), capability_reuse_validated (build 2,
24, 0 calls, 18 ms) and capability_reuse_verified (build 2, 30, 0 calls, 6 ms). The answers were correct, but the template had
been promoted by dimensional analysis, which row 47 no longer accepts. With the corrected rule the room-wall template is a
candidate (reclassified in the acceptance store), so these tasks would again call the model. Verified reuse without a model
call is shown by the regression tests on templates with a unique typed reading (`second_instance_is_answered_without_model`,
`stored_templates_become_candidates_once_and_are_kept`), not by this acceptance.

Failed attempts and corrective runs (kept as found):

| Case | Build | Outcome | Cause and fix |
|---|---|---|---|
| context_document (1st) | 2 | budget exhausted after 464 s, 1 553 prompt tokens | the whole document went into formalization; long inputs now skip it (build 3) |
| context_document (2nd) | 3 | "not in context", 66 prompt tokens | the selected segments did not reach the model below the compile budget (build 4) |
| context_document_final | 4 | "not in context", 367 prompt tokens | the lexical atlas chose boilerplate sections; idf term ranking (build 5) |

Peak RSS is the high-water mark of the process: once the model is loaded, it stays at the model size for every later case.
Rows are single runs without repetition statistics. Model-free routes and model routes answer different tasks, so their times
are not compared with each other. Like-for-like comparisons within these data:
- the identical free-text request: 285 s and 3 model calls the first time, 8 ms and 0 calls from the memo (build 3);
- the same document question: the whole document is 1 553 prompt tokens (build 2, failed run), the selected segments 345
  (build 5).

Remaining neural latency on 4 vCPU (measured): 35–37 s for one knowledge call, 66 s for the document answer, 176 s for a
two-call formalization, 248–285 s for free text with bounded reasoning. Energy is not measured, because the machine has no
power counters. An estimate at an assumed 10 W per busy core gives about 8 kJ for the free-text case (782 CPU-s); this is an
estimate, not a measurement.

Remaining limitations: dictionary answers depend on Wiktionary coverage; 18 of the 23 legacy templates are candidates without
a stored task text, and they, like the room-wall template, stay candidates until a task with a unique typed reading confirms
them; tasks that the typed composition cannot read are always answered through the model; formalization costs 60–180 s on
4 vCPU; the memo is invalidated by every binary change (by design); document retrieval ranks by terms and lexical proximity,
not by meaning; tensor-train compression of the IQ3_S weights gives no smaller exact form in the four tensorizations tested (TC-008C correction below); one run per
case.

## TC-008B — recombination of existing database capabilities (2026-12-29)

Each row names (1) the existing implementation reused, (2) the gap before, (3) the production call site, (4) the correctness
conditions, (5) the regression evidence and (6) the benefit, measured or marked unmeasured. RustedDuck is pinned at
`b11f59a0` (Cargo.toml); nothing in RustedDuck was changed.

| Mechanism | (1) Reused | (2) Gap before | (3) Call site | (4) Correct when | (5) Regression | (6) Benefit |
|---|---|---|---|---|---|---|
| Fact search | RustedDuck `hybrid_search` (BM25 posting lists, snapshot-bound index reused across queries), lexical channel only | facts were found through the lexical atlas plus a keyword scan; the text was stored hex-encoded and twice (fact table and atlas import) | `Memory::search` (`src/memory.rs`), used by routes 4–5 and the memo check | the decoded text is indexed (`croc_doc`, schema v5, migration copies and decodes old facts, fact table keeps provenance and validity only, history keeps superseded text); an exact title match ranks first; the atlas only adds candidates when BM25 returns fewer than k; only valid facts are returned | `facts_lexicon_turns_survive_reopen` (identifier `P-7` vs `P-17`, migration, single storage, history) | unmeasured (no timing run); within the memory database the text is stored once (the knowledge store keeps its content-addressed segments, which the atlas fill reads) |
| Document segment retrieval | `Database::hybrid_search` on an in-memory table of the document's segments | own idf scan written for TC-008 | `Knowledge::retrieve` (`src/knowledge.rs`), context stage of long inputs | the question itself is excluded; BM25 hits first, atlas neighbours of the same document fill the remaining places; result in document order | `retrieves_the_section_with_the_asked_fact` (tests/knowledge.rs) | unmeasured; own ranking code removed |
| Incremental assessment | RustedDuck `DependencyBuilder` / `DependencyGraph::apply_rows` (delta propagation, operator interning, equal-output cutoff), natural-number weights (u128) | none: no incremental reassessment existed in the product | `crocmonster assess [FILE.csv]` (`src/assess.rs`); receipt written to `croc_receipt` | observations D[slot,east,west] and policy admissibility A[east,west,state] are source factors; memberships = project(D ⋈ A, [slot,state]); a change is two row edits on D; a demand pair not yet covered adds its policy rows (changed applicability condition) in the same update; unknown slot, duplicate slot or out-of-range demand → `Unknown`, state unchanged; a new decision is required iff a membership changed | `single_slot_change_recomputes_and_counts_memberships` (brute-force reference); Telekom workload `decision-equivalence-v1/run-assess.sh`: output equal to `expected.csv` for both scenarios | measured once (one run, 4 vCPU): scenario 1 (400 slots, 375 changed) build 0.021 s, update 0.034 s, total unchanged so propagation stopped there and no new decision is required; scenario 2 (1 slot) update 0.1 ms, 9 memberships changed, decision required. With 94 % of the slots changed, the update is not faster than a rebuild; a speed benefit for sparse changes is not measured here |
| Context compiler | existing `context::compile`, `Procedure` input, verified capability store | procedures were never supplied (`&[]`); near-duplicates (Jaccard ≥ 0.85) were merged even when a number or a negation differed | both compile calls in `route_model` (`src/bin/crocmonster.rs`), procedures from `Solver::procedures` (verified templates only) | exact duplicates (lossless) and near-duplicate merges (lossy) are counted apart; near-duplicates with different numbers or negation words are kept as separate units | `contradictory_near_duplicates_are_kept_apart`, `compiles_dedups_and_keeps_critical_numbers` | unmeasured; the receipt now states exact / near / kept-apart counts and the procedure used |
| E1 generation | existing E1 sampler and tokenizer | confidence computed for every call; full-vocabulary sort on a grammar miss; text re-decoded every token; no deadline inside prompt processing | `runtime/src/e1.rs` (`Llm::feed`, `Llm::generate`), all model calls | confidence only when the caller uses it (probe); a heap returns the same first fitting token as the full descending sort (ties: lower id); stop strings checked on an incremental buffer; the deadline is checked between prompt chunks and between tokens; formulation requests are answered in one bounded call, not escalated into reasoning | `heap_selection_matches_the_full_descending_order` | unmeasured (no model run in this slice) |
| Request lanes | existing single compute thread and channel | a cheap request waited behind a running neural call; identical concurrent requests were computed twice; no queue deadline | `St::serve`, `St::poll_cheap` (`src/bin/crocmonster.rs`) | between two generated tokens the compute thread answers queued requests whose routes need no model (model lent out, a stand-in panics on use); others are deferred; identical concurrent requests (same path and body) receive the stored result (single computation, single effect); a request that waited longer than `CROC_DEADLINE_S` gets 503; no extra model instance, no extra thread | smoke test 2026-12-29 (isolated port, no weights): two identical concurrent requests → one computation, one receipt, two equal answers | measured once: as stated; latency benefit under neural load unmeasured |
| Memory dependencies, identity | existing answer memo, conversation store | a memoized answer could override a newer fact; conversation ids were per request | `Memory::answer(key, question)`, conversation id from `conversation_id` / `user` | a memo entry is dropped when a matching fact was fetched at or after it; receipts (`croc_receipt`) are append-only | `facts_lexicon_turns_survive_reopen` (newer fact invalidates the memo) | unmeasured |
| Lexical resources | existing `import-lexicon` (full synonym-set import) | provisioning version not recorded | `install.sh` (`CROC_LEXICON`) | the whole file is imported, never a seed subset; the file is not shipped (its own licence, OpenThesaurus LGPL); its SHA-256 is written to `DATA/lexicon.sha256` | `sh -n install.sh`; import covered by `facts_lexicon_turns_survive_reopen` | unmeasured |
| Resource receipts | existing per-request receipt | no lane, queue time or energy source | `St::serve` | queue time, lane, CPU, RSS, tokens, model calls per request; energy only from a power counter (RAPL), otherwise `null` with "not measured" | smoke test receipt | this machine has no power counter: energy is not measured |

Not integrated in this slice, with reason:
- Knowledge graph ranking (personalised PageRank) for entity → fact links: facts live in the memory database, typed
  relations in the knowledge version store; there is no shared identity between a fact and a graph object yet. Graph scores
  would only order candidates, never prove an answer.
- Semantic channel of `hybrid_search`: no embeddings are stored (`emb` is NULL); the search runs with semantic weight 0.
- Effect admission: the product performs no external effects besides read-only lookups (dictionary, web page); none is
  repeated for a deferred request because fetched results are stored.
- No benchmark campaign was run; the numbers above are single runs.

## TC-008C — certified mathematical transfer (2026-12-30)

Sources read (read-only): PNP-001 `theory/T66-…`, `T133-…`, `T269-…`, `T271-…`, `lean/PNP_TONN_T279_EliminationFramework.lean`,
`theory/T97-…`, and the earlier transfer audit (decision-equivalence, foundation manuscripts F-V9 occupancy quotient Thm 3.1,
F-V12 "only what can change the result is necessary"). No research was reopened; statuses are those of the sources.

### Transfer matrix

| PNP result | Mathematical assumptions | Existing implementation | Production consumer | Avoided operations | Certification status | Evidence |
|---|---|---|---|---|---|---|
| Observational quotient (F-V9 occupancy quotient Thm 3.1: identical behaviour ⇒ one class; T66 §1: quotient of histories by behaviour) | every policy condition is a comparison of east, west or east + west with an integer threshold (holds for the two-site policy after the case split east > local·a, west > local·b; derivation in `TwoSite::quotient`); ≤ 128 states | `src/assess.rs`: `TwoSite::quotient`, `Quotient::class`; certified key = interned membership bitmap (minimal quotient: equal key ⇔ equal complete membership) | `crocmonster assess` | workload scenario 1: 375 changed slots, all in an unchanged class → 0 graph edits, 0 policy evaluations, 0 work units (exact key: 475 edits, 1 215 evaluations, 45 726 work units); quotient size: 361 201 demand pairs (0..600)² → 479 occupied cells → 88 membership classes | derivation (comment in code) plus exhaustive machine check on (0..600)² for two parameter sets; not formalised in Lean | `certificate_is_sound_and_tables_reproduce_every_membership`, `run-assess.sh` (Telekom repo) |
| Exact functional dependency / independent coordinates | admissibility depends on the state only through its 9 thresholds, on demand only through 3 ranks (east, west, east + west) | `Quotient::members`: tables B_j[k] = states whose threshold j has rank ≥ k; the policy as a formula over 12 words of 128 bits | `crocmonster assess` (every new key) | membership of a new class without visiting states: 0 instead of 81 policy evaluations per key; build of scenario 1: 0 instead of 324 | as above (tables equal direct evaluation at every point of the box) | same test |
| Certified elimination with reconstruction (structure of T279: exact elimination `PNP_TONN_elimAll_sat`, reconstruction `PNP_TONN_wit_sat`) | T279 is stated for Boolean Shannon elimination; here the eliminated variable (slot) is summed with natural weights, so T279 is not used as the proof: Σ_slot \|members(key(slot))\| = Σ_key n_key·\|members(key)\| by distributivity | D[key] with slot counts as weights; `Assessment::membership(slot)` reconstructs each slot's complete membership from its key | `crocmonster assess` | join rows 12 100 (TC-008B, slot × state) → 484 (exact key) → 121 (certified); update scenario 1: 34 ms (TC-008B) → 4.3 ms (exact) → 0.3 ms (certified), single runs | direct proof (distributivity); slot-by-slot equality against the exact key tested | `quotient_and_exact_agree_slot_by_slot` |
| T133 certified Krylov closure, T395 invariant subspaces | linear recurrence of bounded order; T133 conditional/checked, its invariance part closed in Lean via T395 (T133 header, 2026-12-29) | `calc::next_recurrence` on RustedDuck `observable::ScalarRecurrence::fit` (Berlekamp–Massey over Q) | sequence-continuation route (`sqlexec`, intents) | continuation without a model call; O(r² log t) instead of t steps | in the product a fit to observed terms (`RecurrenceOrigin::Fitted`): a hypothesis, not a certificate; the certified variant needs a transition system (`from_transition`), which no production request supplies | `minimal_recurrence_by_hankel_rank` |
| T269/T271 parity compensation (XOR-defect identity, primal–dual side) | Boolean constraint problems; T269.1 proved, T271 class-specific | `src/compensate.rs`, `src/select.rs` | count/solve primitives of `formal.rs` and `sqlexec.rs` | work on the smaller of primal/dual side instead of 2^n assignments | as in the sources | select/compensate tests |
| T138 exact-one residual closure | small hard Exact-One instances | `src/search.rs` | `select` | closure replaced by short search where closure needs linear degree | as in the source | `select.rs` tests |
| Program equivalence (exact normal form) | rational-function fragment | `src/exact.rs` (`decide`) | capability acceptance (`pipeline.rs`) | repeated formalization and model calls once two templates are proved equal | proof inside the fragment, evidence only outside | `exact.rs` tests |
| T97 implicit rank reconstruction (A = UV + R over GF(2)) | GF(2) matrix–vector products y = Ax | `src/linear.rs` (`Factors::find`) | none yet: the production GF(2) work (parity space in `compensate.rs`, affine route in `select.rs`) eliminates by rank but does not evaluate a fixed matrix on many vectors, which is where A = UV + R saves work | — | implemented, no consumer (see rank-reduction table) | `linear.rs` tests |
| Tensor-train compression / separability (V16 §9.27/§9.32, T266: TT rank depends on axis order) | low TT rank in some axis order | RustedDuck `TensorTrain::try_compress` | weight-tile applicability check (`tests/tt_weights.rs`); no production consumer | — | corrected 2026-12-30: three of four orders had been rejected by a dimension guard before factorization; fixed, all four now factorized (table below) | `tests/tt_weights.rs`, RustedDuck b74f204c |

Costs of the certificate (included in all numbers above): construction 0.2–0.5 ms per process, 2 888 bytes (threshold lists and
tables), rebuilt instead of stored. Invalidation: the contract string holds every decision-relevant parameter (local cover,
shared factors, site maximum, digest of the state list); any change means a new `Assessment` with a new certificate, at the same
construction cost. Keys that no slot uses any more keep their policy rows (scenario 2: 89 rows, 40 live) so a return to them
costs no evaluation. Certification failure (overflowing parameters, more than 128 states) falls back to the exact key with
identical results (`no_certificate_falls_back_to_exact_keys`). Model calls on this path: 0 in both modes. Energy: not
measurable on this machine.

### Production paths (§3)

| Path | Transfer | Status |
|---|---|---|
| Intent recognition | canonical minimal DFA (all patterns, minimised automaton) | existing; a standard construction, not a PNP result |
| Mathematical computation | T133/T395 recurrence, T269/T271 compensation, T138 search, exact program equivalence | existing consumers (matrix rows above) |
| Knowledge graph | none applicable: ranking orders candidates, no certificate | not integrated |
| Persistent memory | exact canonical keys (answer memo: digest of every input that determines the answer) | existing |
| Context compilation | exact duplicates removed losslessly; near duplicates merged only with equal numbers and negations | existing (TC-008B) |
| Tensor operations, attention, inference | exact state reuse for identical prefixes (deterministic kernels); exact TT over weight tiles now executable in every order, no smaller form found | existing; TT without consumer |
| Database execution | RustedDuck kernels (dependency graph, BM25, exact rationals); composite GROUP BY keys drop dependent coordinates (rank certificate or other functional dependency), now counted | existing; counters new (RustedDuck e4d21ff0) |
| Operational assessment | observational quotient, functional dependency tables, slot elimination with reconstruction | **new in TC-008C** |

### Tensor train and rank reduction — correction (2026-12-30)

**Tensor-train guard.** RustedDuck `TensorTrain::compress_uncached` rejected every unfolding with more than `MAX_DIM` = 32
columns before factorization (`rows>MAX_DIM||suffix>MAX_DIM`). Of the four tensorizations in `tests/tt_weights.rs` only
32×32 was therefore factorized; [4,8,4,8], [4,4,8,8] and [8,8,4,4] (first unfoldings with 256, 256 and 128 columns) never were.
The earlier statement "no benefit for the IQ3_S weights" was not supported for those three orders and is withdrawn. Fix
(RustedDuck b74f204c): bond ranks are bounded by the row count, so only `rows ≤ MAX_DIM` is required; wide unfoldings go to
the existing exact row kernel (`factor_uncached` → `factor_rows_checked`, work-metered). No new kernel. Tests: equality
tensor [a=c][b=d] declined in sequential order and compressed interleaved to ranks [1,4,1,8,1] (axis order decides, as in
V16 §9.27); a separable tensor gives rank one; all-ones [2,8,8] now compresses to 18 of 128 coefficients.

Re-run with the corrected kernel (file reads only, no inference), 64 tiles (32 each of `blk.20.ffn_gate_exps` and
`ffn_up_exps`, `Qwen3.6-35B-A3B-GQ3T.gguf`), 4 orders each, 0.48 s. `try_compress` declines all 256; a decline alone does not
say why (exact i128 elimination of these codes overflows: Bareiss intermediates reach ~10^100). Correction 2026-12-30: an
earlier sentence here inferred "rank ≥ 16" from the 32×32 decline; that inference was unfounded and is replaced by a proof.
The test now computes every unfolding rank: exactly over Q where the shared kernel (`exact_row_rank`, RustedDuck abe01089)
stays in range, otherwise the rank mod 3 of a ≤ 128-column block (RustedDuck GF(3) vector arithmetic), which is a proved lower
bound of the rank over Q. The minimal TT ranks of an order are the unfolding ranks, so Σ r_{k−1}·n_k·r_k with these bounds is a
proved lower bound of the smallest exact train. Result (min over tiles): gate 1 088 / 1 168 / 1 360 / 1 224, up 1 152 / 1 232 /
1 360 / 1 224 coefficients for [32×32, r1r2c1c2, r1c1r2c2, r2c2r1c1], against 1 024 dense. 32×32 tile ranks ≥ 17 (17..30),
so eliminating dependent rows first (A = UV) also costs ≥ 17·64 = 1 088. Proved negative for these tiles and orders over Q:
no exact train and no exact rank factorization is smaller than the tile. The IQ3_S block itself already stores the
1 024 weights as exactly reconstructible independent data in 440 bytes (scale, grid index, sign bits).

**Rank reduction across the paths.** Domain stays explicit: GF(2) (parity), Q/Z (exact integer/rational elimination),
Boolean (bitmaps, closure).

| Mechanism (domain) | Kernel | Consumer | Measured | Category |
|---|---|---|---|---|
| GF(2) rank elimination, count = 2^(n−rank) (Schaefer affine route; T269/T271 parity space) | `select.rs`, `compensate.rs` on RustedDuck `gf2` | `formal.rs`, `sqlexec.rs` count/solve | work on the smaller of im L / ker Lᵀ instead of 2^n assignments (`compensate.rs` tests) | implemented, production consumer |
| GF(2) implicit factorization A = UV + R (T97) | `linear.rs` `Factors::find` | none: no fixed GF(2) matrix is applied to many vectors on a production path | — | implemented, no consumer |
| Composite-key coordinate elimination (Q: Newton coefficient row in the exact row span = rank certificate; other functional dependencies) | RustedDuck `CompositeKeySpace::bind` | every GROUP BY / join over 2–16 stored columns | counters new (e4d21ff0), shown by the shell `.timer`. Native run of the Telekom regression batch (71 statements): 0 binds, 0 declines (its GROUP BYs run on computed CTE relations; the key-space path works on stored columns). Controls through the shell: `GROUP BY a,q,s` on a generated table 3 → 1 coordinates, 2 eliminated as other dependencies (a injective affine); `GROUP BY q,s` (q non-injective quadratic, s = 1000q + 42) 2 → 1, 1 rank-certified, groups exact | implemented, consumer reachable; not reached by this workload |
| Exact integer TT / matrix factorization (Q) | RustedDuck `tensor.rs` (`factor_rows_checked`, `rank_certificate::factor_runtime`) | weight tiles (check only); SQL observation quotients inside RustedDuck | above | implemented; blocked by representation until b74f204c, now executable, no gain on the tiles |
| Exact linear solve (Q) | RustedDuck `solve_exact_linear` | `symbolic.rs` (formula fitting) | — | implemented, production consumer |
| Linear recurrence (Q) | RustedDuck `observable::ScalarRecurrence::fit` | `calc::next_recurrence` (sequences in `sqlexec`, intents) | fitted (Berlekamp–Massey), not certified; the certified `from_transition` needs an explicit transition matrix, which the input does not give | implemented, consumer; certification not applicable |
| Observational quotient, canonical membership (Boolean) | `assess.rs` (threshold tables, interned membership bitmaps) | `crocmonster assess` | 4 join rows instead of 12 100 (TC-009: STATE eliminated before the join); 0 policy evaluations; certificate 2 888 bytes, 0.2–0.5 ms | implemented, production consumer |
| Minimal DFA (Boolean, Myhill–Nerode quotient) | `regex-automata` | intent recognition | — | implemented, production consumer (standard construction) |
| Rank reduction of attention / model states (floating point) | — | — | an exact rank cut would change outputs; decision equivalence requires exact reuse (`statecache`) | not applicable (assumption fails) |
| Knowledge graph, context compilation (text) | — | — | no algebraic matrix whose rank decides anything; exact canonical keys and duplicate removal are used | not applicable |

## TC-009 — final transfer audit PNP/YM (2026-12-30)

Contract: `TC-009` (final audit, no new research). Sources read on the current main (statements and status taken from the files):
PNP T279 (`lean/PNP_TONN_T279_EliminationFramework.lean`, exact elimination `elimAll_sat`, witness reconstruction `wit_sat`,
cost `runCost_le`; Boolean Shannon elimination), T283 (`lean/PNP_TONN_T283_SharedDAG.lean`: hash-consed DAG, exact node
accounting `PNP_TONN_accounting`, restriction does not grow the DAG `dist_subst_le`), T369/T420 (`theory/T420-…`, Lean
`lean_oai/PNP_TONN_A_Accounting.lean`, 17 theorems, 0 sorry: amortised work Σw_i + Ψ_T ≤ Ψ_0 + Q·Σd_i), T422 (`theory/T422-…`,
43 Lean theorems: projection ∃z F = F₀ ∨ F₁ through the cofactor violation sets); "T422Mixed" does not occur in the readable
corpus files. YM T148 (Satz 54 trace-Jensen compression step, Satz 55 leakage dichotomy, BEWIESEN; restricted to isometric or
contractive linear compressions), T150 (Feshbach–Schur isospectral reduction, Satz 56 vacuum dominance, Satz 57 time-doubling
identity, Satz 58 monotonicity, BEWIESEN). All YM statements concern positive transfer operators over R.

| Source | Preconditions | Implementation | Production consumer | Combined mechanisms | Avoided (measured) | Memory | Certificate / reconstruction | Limits |
|---|---|---|---|---|---|---|---|---|
| T279 elimination + F-V9/T66 quotient | variable absent from the other factor; behaviour determined by thresholds | `assess.rs` (A[key] = \|members\|), RustedDuck dependency graph | `crocmonster assess` | quotient → canonical key → elimination of STATE before the join → incremental row edits | scenario 1: join rows 121 → 4 (exact mode 484 → 16), scenario 2: row edits 42 → 3, work units 2 621 → 114; exact mode scenario 1: edits 475 → 34, work 45 726 → 3 718; 0 policy evaluations certified | factor rows [4,121,121] → [4,4,4] | certificate 2 888 B, 0.3–0.5 ms per process; membership reconstructed from the key map | thresholds must be integer comparisons (two-site policy); > 128 states → exact key |
| Rank certificate (exact row span) + functional dependency | key columns without NULLs, values in Q-span of admitted columns | RustedDuck `observed_span_det` on `factor_observation_rows` (abe01089) | every GROUP BY/join over 2–16 stored or CTE columns | rank test → coordinate elimination → smaller slot table | `GROUP BY a,b,s` (s = 90a+65b): 3 → 2 axes, 1 rank-certified, exact groups; was declined before | slot table radix 3·3 instead of 3·3·311 | O(m²n) exact elimination, work-metered (262 144 units), declines are safe | affine dependencies only; Telekom batch: its GROUP BYs reach the multiway/aggregate path (0 binds) |
| T283 hash-consing | equal subterms | CrocIR (`ir.rs`, hash-consed, blake3 identity) | stored procedures (`symbol.rs`) | canonical program identity → reuse | existing | shared subterms stored once | hash per program | — |
| Canonical model input + persistent memory (exact reuse) | greedy decoding deterministic; output determined by model identity + token sequence | `ask`: call key over identity, tokens, max, grammar, think; `Memory::stored` | every model call (formalization, document, bounded reasoning) | lexicon canonicalisation and context compilation → identical token input → stored output | a repeated model input costs 0 model calls (`model_calls_reused` in the receipt); not exercised in the acceptance run (no model benchmark) | one row per distinct call | blake3 over the input; outputs cut by deadline or disconnect are never stored | only bit-identical inputs; facts are part of the input, so no invalidation is needed |
| T420/T369 amortised accounting | potential Ψ = stored certificate | receipts (`croc_receipt`) | `assess`, chat receipts | certificate built once, Ψ amortised over updates | accounting framework, no extra computation | — | — | accounting, not an optimisation by itself |
| TT + rank reduction (V16 §9.27, T266) | exact over Q | RustedDuck TT (b74f204c), `exact_row_rank`, GF(3) lower bound | weight-tile check only | rank elimination → TT in 4 orders | proved: smallest exact train ≥ 1 088 > 1 024 (see above) | none possible exactly | — | **proved negative** for these tiles; IQ3_S already stores independent data only |
| YM T150 Satz 57 time doubling / Krylov | linear recurrence or explicit transition matrix | RustedDuck `observable` (`polynomial_power`, `ScalarRecurrence::term`) | sequence route (`calc::next_recurrence`) | recurrence → reduced polynomial powering instead of n steps | existing; certified only with an explicit transition matrix (`from_transition`), fitted otherwise | — | — | fitted recurrences are hypotheses (labelled) |
| YM T148/T150 operator compression, Feshbach–Schur, Gram/HS | positive operators; isometric/contractive compressions; error bounds in operator norm | RustedDuck `TensorTrain::transform_gram`, `solve_exact_linear` | none for attention/model states | — | — | — | — | **not applicable on the model path**: decisions require bit-exact states; an approximate spectral cut needs an error bound on the model output, which these results do not give (they bound spectra of positive transfer operators). Valid negative; exact state reuse (`statecache`) stays |
| Knowledge graph PPR (Krylov) | stochastic transition matrix; seeds from term evidence | RustedDuck `StreamedGraph::personalized_pagerank` via `graph.rs` `Ranking::rank` | `Memory::search` fill (TC-009A, see below) | BM25 hits → seeds → PPR over documents and shared segments → atlas | see TC-009A | streamed graph, `RANKING` reservation | ranking only; validity + keyword overlap verify every fact | single-document `retrieve`: star graph, uniform scores, not used there |
| GF(2) A = UV + R (T97) | fixed GF(2) matrix applied to many vectors | `linear.rs` | none | — | — | — | — | missing consumer; the parity contraction already uses RustedDuck's adaptive/hybrid routes |

Exclusions reassessed (TC-009 §3): Tensor Train and rank reduction on weights — proved negative over Q (not an implementation
limit any more); rank reduction in SQL — was an unsupported representation (row-index polynomials only), now integrated on
observed values; knowledge graph — missing consumer; attention/model states and spectral compression — assumption fails
(exactness); context compilation — exact deduplication exists, no algebraic object; intermediate SQL representations — the
Telekom batch's aggregates run on the multiway/aggregate path, and its natively failing sections are SQL-surface gaps
(expression-node limit sql.rs:1612, computed JOIN outputs), not mathematical limits (closed in TC-009A).

Acceptance (one bounded run, revisions RustedDuck abe01089, CrocMonster this commit): `run-assess.sh` certified and exact equal
to `expected.csv`; RustedDuck lib 3 210 passed; `tt_weights` 3 passed incl. the tile check; native batch EQUIVALENCE equal to
`expected.csv`.

## TC-009A — final integration and product acceptance (2026-12-30)

Model-call reuse (`src/bin/crocmonster.rs`, CrocMonster ef2ee89). The call memo key `call-v2-…` (model identity, tokens, max,
grammar, think, confidence flag) is looked up before any state preparation (`block`) and before the budget check. An entry stores
the text together with its execution record (`llm::Use`: prompt, reused, generated, prompt/gen time, confidence), so a hit returns
the same `Use` as the fresh run; routes that read `u.conf` and `u.generated` behave identically. Only complete runs are admitted:
not cut by budget, deadline or client loss, no error, non-empty, and with `think` only when an answer follows `</think>`, so a hit
never needs a continuation state that was not stored (open reasoning continues from the live history and is never cached).
Entries without the record (v1, text only) are not reused. Tests `call_reuse_tests` (3, no inference).

Knowledge retrieval with PPR (`src/memory.rs`). `Memory::search` keeps BM25 term evidence first, but only rows with
`lexical_score > 0` (as `Knowledge::retrieve` already did; zero-score rows used to fill the list in insertion order). When fewer
than k remain, the BM25 hits seed personalised PageRank over the `contains` relation in both directions (documents ↔ their
content-addressed segments); documents with positive score follow, then atlas neighbours. Validity and keyword overlap still decide
every fact. Test `search_fills_with_structurally_linked_fact` with negative control: with PPR the fact sharing a segment with the
BM25 hit is second; with PPR disabled a lexically closer unrelated fact takes that place (test fails). Cost: one streamed graph
build over the store per fill (only when BM25 has fewer than k hits).

Sources read (TC-009A §3, read only):
PNP `lean_oai/PNP_TONN_TSP_Chain.lean:3960` `PNP_TONN_t422_mixed_endpoint` (file: 0 `sorry`, no `axiom` declaration; axioms printed
at :4924, not re-run here). Transferable parts and their production counterparts:
(a) merging of prefixes with equal key on the read coordinates, exact (`dag_exact`), level size ≤ 2^ρ with ρ the F₂ rank of the
directions on the read variables → the same pattern over Q: composite keys reduced to rank-certified coordinates
(`observed_span_det`) and the Telekom check's observational quotient (rows merged on the four demand values the decision reads;
precondition: the membership expression reads only those columns and `tc_counts`, checked in the SQL text);
(b) independent blocks, decision factorises, work additive → `assess.rs` factor model D⋈A;
(c) one execution value read by decision, reconstruction and plan → the v2 call entry (text and execution record from one run);
(d) work identity W_total + W_reuse = W_orig + W_comp → reductions are reported including construction cost (stage tables,
graph build). F₂ parity structure itself has no consumer in this product.
YM `formal/YM001/YM_TONN_GramContraction.lean` (strict pointwise q_a < q_b on a finite-dimensional span ⇒ uniform r < 1; weighted
squaring needs w ≥ w_min > 0; counterexample without it) and `YM_TONN_HSProjection.lean` (0 `sorry`; for a positive transfer
operator with spectrum in [0, λ₀] the projected certificate Tr Tⁿ·A(m)/A(m+n) − 1 bounds the excited trace and is antitone in m).
Precondition check for PPR, ~~bipartite ⇒ not positive ⇒ not applicable~~ (corrected 2026-12-30, TC-010: bipartiteness alone
is no exclusion). With W = [[0,B],[Bᵀ,0]] (documents ↔ segments), P = D⁻¹W and seeds on documents only, every even power of P
maps documents to documents. The PPR fixed point π = (1−d)·p·Σ dᵏPᵏ restricted to documents is therefore
π_D = (1−d)·p·(I − d²·P_DS·P_SD)⁻¹ = PPR(P_doc, d², p)/(1+d) with the two-step operator P_doc = P_DS·P_SD (exact in real
arithmetic; same order up to floating-point near-ties). P_doc is similar to G·Gᵀ, G = D_d^{-1/2}·B·D_s^{-1/2}, so it is PSD with
spectrum in [0,1]: the positivity precondition of `YM_TONN_HSProjection` holds for P_doc. Condition: no seed-reachable document
without segments (its dangling mass would return to the seeds after one step and break the parity). Consequences:
(1) segments of degree 1 contribute only a document self-loop and can be eliminated exactly, degree-2 segments become one
document edge; hubs stay (d_s² two-step entries against 2·d_s bipartite edges, so the two-step graph is built only where it is
smaller; not implemented, the component build below is the larger saving); (2) the HS certificate is applicable as an a-posteriori stop certificate on P_doc; the standard bound d^k already
holds, so it pays only with a spectral gap, not measured, not adopted; (3) larger saving found while checking: `Memory::search`
rebuilt the whole document–segment graph on every call. `Graph::ranking_around` now builds only the seeds' connected component
(exact: restart and dangling mass return to the seeds, so no mass leaves the component); documents outside it are not read.
Gram contraction is noted for TC-010 (uniform contraction of recurrent state error on finite spans).
TT negative: unchanged and scoped to the measured IQ3_S gate/up weight tiles.

Native SQL (RustedDuck 50a23392, Telekom 2276935). The full Telekom regression batch and the scale batch run natively with `-bail`
and equal the reference CSV files and an SQLite run of the original SQL. Engine: per-projection-item expression budget with a
metered statement total (safety limit kept), JOIN outputs admit deterministic numeric functions and resolved scalar subqueries.
Workload: staged materialization (details in `NATIVE-EXECUTION.md` of the workload). Key coordinates over the regression batch:
23 binds, 138 coordinates, 109 retained, 8 eliminated by rank certificate, 21 by functional dependency. Observational quotient in
the scale check: 2 106 081 → 210 762 membership evaluations; remaining hotspot: CASE evaluation over cross products in RustedDuck
(≈ 2.5 µs per row and expression).
Correction (2026-12-30, TC-010): the cross product itself is unnecessary, so a faster CASE evaluator is not the remedy.
Membership depends on (east, west) only through finitely many thresholds (the threshold quotient of `assess.rs`), and the
pair (c, d) enters only through the thresholds 80c+60d and min(80c, 60d). `crocmonster assess` evaluates the scale demand
(66 scenarios, 26 001 rows) with 0 per-state policy evaluations, equal to `expected-scale.csv`, 0.23 s wall (single run),
after sharing the certificate across scenarios (it depends only on states and policy: 66 builds → 1, 22.5 ms → 0.38 ms).

## TC-010 — system optimization (2026-12-30)

- Runtime package `crocmonster-runtime` (`runtime/`, contract `e1/1` in INTERFACES.md §8): same source files, re-exported
  under the old paths; `cargo install --locked --path runtime` gives `croc-e1` (1.8 MB, no RustedDuck).
- Tool contract `croc-tools/1`: `GET /v1/tools`, `POST /v1/tools/call` (`exact_calc`, `assess_admissibility`,
  `knowledge_search`); deterministic, no model call, receipt; `provider_metadata` returned as received.
- Cross product removed: `assess` certificate shared across scenarios; the workload's check query uses rank cells
  (210 762 → 8 667 predicate evaluations, native scale batch 19 s → 2.4 s, equal to the reference).
- PPR fill builds only the seeds' component (`Graph::ranking_around`); two-step operator analysis above.
- Workload online plan: choice per (rank cell, previous state), regression batch 4.0 s -> 2.6 s, equal to the original.
- Two-step document graph built (02f530d): `ranking_around` folds segments into document→document edges
  m_is·m_sj/deg(s) when 3·N_d + Σ_s d_s² < 2·(3·N + 2·E) (damping d², scores ×1/(1+d); degree-1/2 segments become a self-loop/edge);
  components over 2^20 occurrences stay bipartite. Test: document scores equal the full ranking within 1e-8, both modes.
- Closed by decision: trace certificate as stop rule (the change-based stop already follows the real convergence; a certificate
  adds moments, not fewer iterations); speculative decoding (Q9-41 1.00x, Q9-42 0.81x, exact; DO-NOT-RE-ATTACK there);
  prefix cache exists (-cram); paged KV and continuous batching not adopted (single stream; a multi-request batch touches the
  union of experts like multi-token verify, expected).
- Self-review 2026-12-30: request body capped at 8 MiB (413 before allocation, 6972003); tool input digest canonical.
  External: frequency-based expert eviction (arXiv 2611.15842, 12-27 % fewer copies than LRU): no gain on the short Q9-8 trace
  (48 decode tokens per corpus, history LFU = LRU 47.8 misses/token at C=5000); decayed LFU on longer traces untested; ECache stays LRU for now, the lookahead part is the existing next-layer prefetch (E1-5).

## TC-010 completion, 2026-12-30 (second part)

- Runtime sources live in `runtime/src/` (moved from `tools/`, history kept); a copy of `runtime/` alone passes its tests offline.
- Model input preservation: dictionary substitution on whole words only, ambiguous entries removed; `ein`/`eine` are articles,
  not the quantity 1; without a model the verbatim excerpt answers only plain look-ups (no calculation, negation, condition,
  and no digits for a new fetch); the intent suggestion comes only after the deterministic routes. Generic stop-word removal
  is not used: its semantic equivalence is not established (the context compiler, like its template, never drops words
  inside a sentence).
- Acceptance (single run, empty data dirs): 14 model-free cases against f2b0315, every former correct answer unchanged, 5
  former wrong answers now "model needed"; 4 model cases: 3 correct (9 not prime, 2x+1 = 7, 79), "Was ist nicht 3+4?" gave
  −7 (negation read as minus; ambiguous question, not verified correct). Correction: the message of commit 4e36645 says
  "4 targeted cases correct"; correct is 3 of 4 plus one unverified reading.

## Input language and typed numeric reading (2026-12-30)

- `src/input.rs`: the original input is kept; 8 supported input languages (de, zh, en, tr, th, fr, es, it; owner
  2026-12-31), detected by Lingua built with only those 8 models (Apache-2.0, compiled in, ~30 MB RSS, 0.03 s load).
  On a 63-item corpus it matches fastText lid.176 (the engine of Polyglot3) restricted to the same languages: 40/44
  languages, 8/10 math/code "und", mixed 9/9 vs 8/9, at 31 MB instead of 140 MB and without a 126 MB model file.
  Metadata `source_language`, `processing_language`, `output_language` go into the receipt; an explicit output
  request ("Antworte auf Thai") is read from CLDR language names; the model gets "Answer in X." only when output and
  processing language differ. An undetermined input takes the previous message's language or `CROC_LANG`.
- Translation before inference was measured and not adopted: OPUS-MT de-ZH/de-en in pure Rust (candle Marian) lost
  meaning in 6 of 10 questions and cost 0.26–1.1 s per sentence; a human Chinese rendering saved ~3 % input tokens
  with no measurable prefill or CPU gain on this host. Processing language = original.
- `src/numread.rs`: numerals, fractions, percent and operator words are read from reused tables (NeMo ITN,
  Apache-2.0; operator and proportion words from the existing intent rows; synonyms from the lexicon), all parses are
  evaluated exactly and the result is EXACT, AMBIGUOUS (every reading shown), UNSUPPORTED or INVALID.
  "Was ist ein Drittel von 9?" → 3 with 0 model calls; "What is a third of 9?" → 3; nested fractions compose;
  "ein Drittel von 9 plus 3" → both readings (6 or 4). The former phrase function `fraction_words` is removed.
- Limits: genitive forms, fr/es/zh fraction words, single-word language detection (e.g. "merci" stays "und").
- Fact translation (2026-12-31): `crocmonster translate-facts` translates stored German facts once into Chinese
  (OPUS-MT de-ZH, Apache-2.0, run by candle in pure Rust, sentence by sentence; `CROC_MT=DIR ./install.sh` provisions the
  model). The translation is keyed to the fact text, so an updated fact is translated again. Search and verbatim excerpts
  keep the German text; the model reads the Chinese version with "Answer in X.". Measured on three long German sections:
  −26 % tokens and −19 % prefill with a careful translation; on a short Wikipedia summary 41 → 32 fact tokens, 86 → 83
  prompt tokens (the instruction costs 4), same answer. Translation errors are accepted (owner decision); they reach the
  answer (two wrong figures in the long-section test).

## Linguistic input optimization (2026-12-31)

One shared preprocessing module, `src/ling.rs`, native Rust, no extra service or model. Data from spaCy 727aea11
(de/en stop words, tokenizer-exception abbreviations) and spacy-lookups-data 180c5da7 (de/en lemma tables), both MIT
(`data/spacy/LICENSE`). Number words come from the NeMo tables, negations from `context::NEG`, language from the
Lingua detection in `input.rs`.

- Analysis: tokens with byte spans, classes NUM, NEG, OP (logical operators, quantifiers, math symbols), IDENT
  (digits or inner capitals), ENTITY (en names inside a sentence), STOP, CONTENT; lemmas; sentences (abbreviations
  such as "z.B." and "Dr." do not end one).
- Retrieval form `ling::terms` (lemmas, stop words removed, NUM/NEG/IDENT/ENTITY kept). It replaces the body of
  `context::keywords`, so memory search, the context compiler (scoring and near-duplicate detection) and fact overlap
  all use it. It is lossy by design ("Den Hund beißt der Mann" = "Der Hund beißt den Mann"). It only selects
  candidates; it is never a model input or a cache key.
- External query form `ling::query_words` (the same words, surface forms, in text order). It is used for the Wikipedia
  query and verbatim excerpts. Before, the query was a hash-set join, in random order per process; that is the likely
  cause of the earlier "Anna/Ben/Clara" flicker.
- Model form `ling::model_input`: NFC; removes filler interjections ("ähm", "äh"; English "um") and extra whitespace. It
  returns the original whenever a protected token (NUM, NEG, OP, IDENT, ENTITY) would differ. Applied in the request
  path (`chat_lane`, step "input: removed fillers …"). The answer memo key is computed over this exact model input.
  Stop-word and article removal for model input is not done: articles carry case and relations.
- Tool `optimize_input` in `/v1/tools` (croc-tools/1): classes, lemmas, sentences, retrieval terms and model input,
  with a receipt (model_calls 0).
- `numread` falls back to the lemma tables for number words after its suffix rules.

Measured (2026-12-31, n = 1 per item, deterministic):

| Item | Result |
|---|---|
| Lemma tables | 396 148 entries; build 0.15 s once per process; RSS +34 MB; source data 9.2 MB in the binary |
| Preprocessing | 1.2 ms per question (model form + terms, including language detection) |
| Model form, 80 gauge questions | 0 changed, so 0 tokens saved (no fillers in the set) |
| Model form, filler examples (Qwen tokenizer) | 12 → 6 and 12 → 10 tokens |
| Article removal, for comparison | "Den Hund beißt der Mann." 7 → 6 tokens, but the case is lost; rejected |
| Memory retrieval | ~~"Wie viele Kilometer ist der Rhein lang?" now finds the stored fact~~ — correction 2026-12-31: derived on paper, not measured; the baseline finds it too. Measured over 6 phrasings: lemma and baseline retrieval give identical results |
| Model-free gauge (80) | correct excerpts 25 → 24 (the lost one was the article on the number 6 for "hexagon"); wrong excerpts 14 → 19; abstentions 41 → 37 |

Gemini tokens: not measured (no API key for countTokens available); Qwen counts are not used as a substitute.

Limitation: the deterministic query finds a Wikipedia page more often, and the gate that lets a verbatim excerpt answer
without a model is unchanged, so the model-free fallback shows more wrong excerpts (always labelled "wörtlicher
Auszug ohne Modell" with source). Tests: lib 111 (+3 ling, +1 ignored footprint), bin 5 (tool test includes
`optimize_input`).

## Learning optimization loop — audit (2026-12-31)

Audit only, nothing built. Full matrix: Telekom-Challenge `OPTIMIZATION-LOOP-AUDIT.md`.

- Learning that exists: RustedDuck `ExecutionLearner` (`src/planner.rs:133`, two-arm cost selection between exactly
  verified contraction plans). It is uncommitted work in the RustedDuck checkout dated 2026-12-11, not in pinned
  50a23392, and is process-local. Also the adaptive operator selection prototype (branch
  `cc/adaptive-operator-selection`, Python): exact applicability gate plus an economic policy. And the verified
  capability store (holdout 118/120 correct, 0 wrong).
- Data: the receipt (`croc_receipt`) has route, tokens, times, CPU, RSS and steps. 51 receipts exist, all developer
  traffic. There is no verdict field, no feature key, no user correction channel and no energy reading (no RAPL on
  this host).
- Smallest integration: (1) add `features`, `verdict` and `policy_version` to the receipt; (2) persist the planner
  cost table in RustedDuck; (3) cache admission and retention by observed reuse. Policies may choose only between
  alternatives proven equivalent (verified plans, exact keys, bitwise kernels): shadow mode first, then automatic
  rollback on a cost regression or any change in the verdicts. Learned routing, compression or ranking is deferred,
  because no reference answers or equivalence oracle exist.

### Correction and selective use (2026-12-31, later the same day)

- The linguistic forms are now opt-in per consumer: `CROC_LING` takes a comma list of `retrieval`, `context`, `web` and
  `model`, or `off`. The default is `model`, which only applies the guarded filler removal. Memory search, the context
  compiler and the web query use the baseline keywords again (`context::keywords`, unchanged since TC-008), because
  lemma retrieval showed no measured gain and the linguistic web query a regression.
- Regression fix: the web query now uses only the question sentence (up to the first "?"), in deterministic text order.
  Answer-format instructions ("One word.", "Nur die Zahl.") are no longer search terms.
  Model-free gauge (80): baseline 25 correct / 14 wrong / 41 abstain → final 24 / 13 / 43. The only loss is a
  coincidental hit: for "hexagon" the old excerpt was the article on the number 6.
- Receipt v2 (`croc_receipt`, RustedDuck-backed): `receipt_version`, `features` (route class, binary-log size
  classes of characters and words, digits, negation, question, active linguistic consumers, turns; never the text),
  `verdict` (from the check the route performs before it answers: `cross_checked`, `dual_checked`,
  `verified_template`, `replay`, `source_verbatim`, `grounded_numbers`, `stored`, `unverified`, `abstain`), and
  `policy_version` (binary, linguistic consumers, τ, adapt, language). Export with `crocmonster receipts` as JSON lines.
- ExecutionLearner reuse: it is uncommitted work in the RustedDuck checkout and was not modified. Once it is in
  RustedDuck main, `constraint.rs:104` can call `evaluate_projected_with_learner` with a learner that lives as long as the
  serving process. Its context key (binary-log buckets) matches the receipt's size classes. The pinned main already
  has `NativeOptimizerHook` (`optimizer.rs`), a policy that may only decline candidates: the docking point for a later
  learned strategy. No second learning framework was added.

## Closed loop: learned plan choice (2026-12-31)

Existing parts connected, none recreated. RustedDuck `ExecutionLearner` (reconciled into main e8fc6177; it chooses only
between the planner's admissible plan and the direct contraction, so results are exact either way) runs at the kernel
count `constraint.rs` (`evaluate_projected_with_learner`, one process-wide learner). Its state is stored as append-only
versions in `croc_policy` (schema 8, version = blake3 of the state) after each request that changed it, and loaded at
`serve` start. `CROC_LEARN=off` keeps the planner's baseline; `CROC_LEARN=<version>` pins/rolls back. Requests run under
a recording `NativeOptimizerHook` (admits all = baseline, counts candidates per kernel); receipts gain
`optimizer_candidates` and `learner` and `policy_version` gains `;learn=<version>`.
Evidence rule: fewer than 2 measurements per plan keeps the planner's plan.

Tests: `constraint::learned_strategy_keeps_counts_exact_and_round_trips` (200 random instances vs enumeration),
`memory::facts_lexicon_turns_survive_reopen` (versions survive reopen; latest and pinned; unchanged state adds none),
RustedDuck `planner::learner_tests` (rank-two pair, basis plan offered, both plans measured, exact result).
End to end: "Was ist ein Drittel von 9?" = 3 with learner, with a pin and with off.

Measured limit: today's counts eliminate private variables before any join, so pairs never pass the planner's gate
(matched ≥ 2, output > 4× input). The learner records 0 observations (three window families, end-to-end receipts:
0 candidates), and the product runs the baseline plan. No speed-up is claimed.

### Route observability and freeze (2026-12-31)

Receipts gain `select_routes`: the CrocSelect counting routes (`select::count`, per-thread tally, `take_routes`) taken
by the request. Every strategy level is now in the receipt (answering route, counting route, offered kernels, learned
plan version, verdict). This is operational infrastructure for adaptive optimization, not a proven improvement; the
baseline stays until evidence supports a change, and only existing workloads and operational receipts are evaluated.
Test `select::tests::count_routes_are_tallied_per_thread`. Development frozen by owner instruction.

## Web infrastructure recombination (2026-12-31)

Existing components connected to the product web route; nothing new was built besides the glue in `tools/web.rs` and
`acquire()` in `src/bin/crocmonster.rs`.

| Step | Component reused | Where |
|---|---|---|
| search | Wikipedia search (existing); otherwise the local research peer over MCP JSON-RPC, loopback only (`CROC_RESEARCH_PEER`, default `http://127.0.0.1:5555/mcp`, `off` disables; non-loopback endpoints are refused) | `web::wikipedia`, `web::research_peer` |
| extract + store | RustedDuck native HTML crawler (feature `html-crawl`): robots.txt, public-DNS pinning, charset, versioned `Source` object in a UnifiedDatabase branch under `$CROC_MEMDIR/web` | `web::crawl`, `web::paragraphs` |
| JS rendering | installed Obscura browser, only when a crawled page yields no readable paragraphs | `web::obscura_text` |
| connect knowledge | knowledge graph `Knowledge::retrieve` (paragraph segments, BM25) and second-brain fact `Memory::add_fact` with source URL and source key | `acquire()` callers |
| reuse | the next request is answered from route 5 (knowledge store) before any external call | existing route order |

Provider labels are literal: the peer is recorded as "Web-Recherche (lokaler Peer: DuckDuckGo/Mojeek, nicht Google)".
It is **not** Google AI Mode and no Google access is claimed; a Google AI Mode provider remains a separate, absent
interface (see the Q18 assessment: blocked by authorization). Known limits: the crawler keeps its 512 KiB body cap, so
large articles fall back to the stored search summary (the step log says so); the peer currently returns no sources
while its upstream search is throttled, which is logged and not circumvented.

Acceptance run (no model installed, scratch stores): "Wie hoch ist der Hesselberg?" — request 1: route 6, search
Wikipedia → crawler stored versioned source (41 718 bytes of paragraphs) → knowledge graph → answer from the search lead ("689,4 m"), 0 model calls,
6.2 s; request 2: route 5 from the stored document, no external call, 0 model calls, 0.02 s. "Was ist ein Drittel von 9?" = 3 (exact route, unchanged).

## E1-A1: CPU kernel optimisation (2027-01-01)

Status: implemented and accepted against the bounded A1 criteria; independent reproduction is outstanding.
Source: [commit fa193c4](https://github.com/tonnestate/CrocMonster/commit/fa193c48df158004b226f18bb0b7e262f3edce52)
(`runtime/src/vdot.rs`, `runtime/src/engine.rs`). Design reference: publicly released
[Google XNNPACK](https://github.com/google/XNNPACK) CPU kernel techniques (BSD-style licence); the two-row Rust kernel
is integrated directly in E1, without adding XNNPACK as a library dependency.

**Diagnosis (before implementation).** A scratch probe used unchanged E1 source and the 250 Q8_0 tensors (1.493 GB
per sweep) from GQ3T, four threads and an 8 GB memory limit. Two interleaved runs, five rounds each, compared the existing
kernel with streaming, cache-resident, scale-preconversion and two-row controls. Hardware counters were unavailable.
The original kernel achieved 10.3/12.7 GB/s against 25.7/33.5 GB/s for streaming the same bytes. L2-resident execution
was 11.4/12.9 GB/s; single-thread DRAM and L2 results were essentially equal. This supports a compute bottleneck for
the tested path rather than a saturated DRAM channel.

The bitwise-equivalent combined probe V3 (preconverted activation scales and shared activation load for two rows) achieved
16.0/17.3 GB/s, +56%/+37% relative to the original probe in the two runs. A two-row control without shared loads did not
show the same gain; its artificial load barrier limits exact attribution. Removing all scale conversions was a deliberately
non-bitwise control, not a candidate implementation. These probe results are not full-model throughput.

**Integration.** `rows_n` calls `q80_multi_v2` for Q8_0 weight rows in pairs, reusing activation scales converted exactly
to FP32 per call and loading each activation vector once per row pair. AVX2 and SSE2 implementations preserve the
reference arithmetic sequence within each row; runtime dispatch selects the supported path. The
`ENG_Q80REF=1` path remains unchanged. No new weight format, dependency or unrelated optimisation was introduced.

| Reported validation | Baseline | A1 |
|---|---:|---:|
| Q8_0 kernel throughput (median, n=7) | 13.7 GB/s | 19.0 GB/s (+39%) |
| Integrated decode throughput (median, n=3 alternating pairs) | 2.249 tok/s | 2.371 tok/s (+5.4%) |
| CPU time per full run (median) | 399.0 s | 377.5 s (−5.4%) |
| Maximum process RSS | 6,869 MB | 6,860 MB (essentially unchanged) |

Validation details: unchanged GQ3T weights, 50% expert-channel selection, four CPU cores, 8 GB limit, no swap,
one warmup and three alternating measured pairs. Decode gains by pair were +2.1%, +6.2%, +7.7%; CPU time fell in
all three pairs. Host load was 5.4–7.0. Unit tests for AVX2 and SSE2 detected deliberately introduced scale errors;
665,600 real Q8_0 rows matched the old kernel bit for bit in each instruction path. The tested 256-token greedy
output was byte-identical in all seven generation runs (including warmup; SHA-256 prefix `ab23b6b3`).
Six runtime tests passed. A complete SSE2-only 256-token generation run has not yet been performed.
Linux 5.15 did not provide the cgroup `memory.peak` value; maximum process RSS is reported instead.

**Interpretation.** The +15% kernel-throughput threshold and the +5% median integrated decode threshold were met,
the latter narrowly. Three pairs on a shared host do not establish a general 5% lower bound.
This test shows unchanged output for its particular prompt and settings, not a general model-accuracy result.
Electrical energy was not measured. The 10/20 tok/s targets have not been reached.

**Transfer follow-up (not implemented at this checkpoint).**

- A2 is authorised: store the already FP16-rounded KV values as FP16 rather than FP32. For the ten full-attention layers,
  two KV heads of dimension 256, and keys plus values, the raw payload is currently 40 KiB per context token;
  FP16 would reduce it to 20 KiB per token. This is a representation-size calculation only. Check bitwise equivalence,
  serialisation compatibility or safe invalidation, restoration/rollback, whole-generation SSE2 and AVX2 behaviour,
  actual memory use and inference time against A1.
- Qwen's original trained multi-token prediction module was already examined in Q9-1, according to the research records.
  The earlier negative speculative-decoding results (Q9-41/Q9-42, TC-010 above) are not reopened without materially new evidence.
- [TurboQuant](https://arxiv.org/abs/2504.19874) is a separate approximate vector-compression research reference, not
  automatically equivalent to the existing weight formats. A4 (certified output-head screening) is pending after A2;
  no performance improvement is claimed. KV quantisation beyond existing FP16 semantics requires separate quality validation.
- LiteRT-LM and Gemma 4 were reviewed as references for CPU inference, weight reuse and model-specific embeddings.
  No additional backend or model architecture is introduced. No suspected leaked model material was used.

