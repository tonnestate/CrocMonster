# CrocMonster Interfaces (CROC-001)

Status: **proposed**, 2026-12-22. These parts exist in code: CrocIR (`src/ir.rs`), receipts (`src/store.rs`), CrocSymbol (`src/symbol.rs`), CrocGraph (`src/graph.rs`), CrocAtlas (`src/atlas.rs`) and the path joining them (`src/knowledge.rs`). IDs refer to [CAPABILITY_REGISTRY.toml](CAPABILITY_REGISTRY.toml). The architecture documents remain unchanged.

## 1. Shared rules

- **One owner per capability.** Component names do not imply separate crates.
- **One persistence engine.** Only RustedDuck writes durable state.
- **One executable IR.** Every executable operation is a CrocIR operation.
- **Exactness is part of the type:** `exact`, `bounded(error)` or `approximate`. An approximate result never becomes exact by passing through another component.
- **Portable Rust defines the result.** Native code must match it.
- **Direct Rust calls.** No interface requires MCP, Python, a GPU or a cloud service.

## 2. Shared data

| Type | Content | Owner |
|---|---|---|
| `Value` | bits, trits, integers or floats, with shape and width | CrocIR, using RustedDuck `BitVector` and `TritVector` |
| `Program` | typed operations, inputs, outputs, content hash | CrocIR |
| `Profile` | instruction sets, cores, memory, disk | CrocHAL |
| `Bounds` | limits for time, memory, disk and selection depth; costs also cover energy, each value marked as measured, estimated or not available | CrocBounds |
| `Candidate` | exact revision, distance, source documents with byte ranges, exact bytes | CrocAtlas |
| `Symbol` | lexical bytes, semantic text, algebraic `Value` or executable `Program` | CrocSymbol |
| `Map` | name, mapping, exactness, axes, precision, region size | CrocAtlas |
| `Decision` | chosen variant, reason, policy version | CrocSelect |
| `Receipt` | program hash, input digest, result digest, backend, status | Executor, stored in RustedDuck |

## 3. Component contracts

| Component | Input → output | State | Reuses |
|---|---|---|---|
| CrocIR | operations → validated `Program` | none | hash-consing pattern of `algebra.gf2.count-ir` |
| CrocALU | operation and `Value`s → `Value` | none | `algebra.gf2.*`, `algebra.gf3.*` |
| CrocCompile | `Program`, `Profile` → executable variant | rebuildable code cache | `execution.native-kernels`, `execution.predicate-jit` |
| CrocSelect | `Program` or `Candidate`s, `Profile`, `Bounds` → `Decision` | read-only policy version | `select.representation` as reference |
| CrocScheduler | `Decision`, `Bounds` → `Receipt` | running tasks | standard library threads |
| CrocMemory | placement request → buffer or key | working buffers | `symbol.column-encoding`, `persistence.*` |
| CrocSymbol | object → symbol with content hash and expansion | versioned in RustedDuck | `symbol.column-encoding`, `context.plan` |
| CrocGraph | graph and seeds → ranked nodes | graph version in RustedDuck | `graph.*` |
| CrocAtlas | query, `Bounds` → `Candidate`s | none of its own | `retrieval.*`, `graph.*`, `context.plan` |
| CrocCore | tokens, state → output, state | session state | E1 runtime, package `crocmonster-runtime`, contract §8 |
| CrocAttention | query, state handle → candidates, state | owned by the CrocCore session | no existing implementation |
| RustedDuck | commit or query → version or rows | all durable state | `persistence.*` |
| CogC | context request → context packet and receipt | none | `context.plan`; Python version as reference |
| PhysalisMe | exported receipts → proposed policy version | offline | `analysis.statistics` |

## 4. Call direction

```text
CogC, CrocAtlas ──> CrocSymbol, CrocGraph ──> RustedDuck
CrocCore (with CrocAttention) ──> CrocSelect ──> CrocScheduler
CrocScheduler ──> CrocCompile ──> CrocALU ──> native or portable kernels
CrocScheduler ──> Receipt ──> RustedDuck ──(offline export)──> PhysalisMe
```

Calls go only in the direction of the arrows. PhysalisMe returns a policy version that takes effect only after acceptance. CrocSelect does not call itself without a depth limit from `Bounds`.

## 5. State lifecycle

1. **Create:** validate the program and calculate its hash.
2. **Select:** read the profile, limits and one fixed policy version.
3. **Execute:** use working buffers. Nothing is durable yet.
4. **Commit:** write the result and receipt in one RustedDuck transaction.
5. **Reopen:** check the digest before reuse.
6. **Discard:** remove rebuildable caches at any time without losing results.

An error or cancellation before step 4 leaves no durable change.

## 6. Verification boundaries

| Boundary | Required evidence |
|---|---|
| Kernel | Same result as portable Rust, including empty input and partial last words |
| Compiler | Same result as interpreting the CrocIR program |
| Selection | Every permitted variant is valid; speed is measured separately |
| Symbol | Exact symbols expand to the original bytes |
| Atlas and Graph | Candidates name their source and exactness; they are not proof |
| Persistence | Digest matches after closing and reopening |
| Lean result | Exact source hash, hypotheses and axiom list |

## 7. Unresolved interfaces

| Item | Decision needed |
|---|---|
| RustedDuck dependency | Revision decided (newest, `d80fcd0e`); licence deferred by the owner |
| Private RustedDuck modules | Which narrow functions to export |
| CrocMemory | Which of its two documented meanings keeps the name |
| Tokenizer | Model family and vocabulary |
| Attention and session state | Model, state format and eviction rule |
| CIR to CrocIR | Which context objects may refer to executable programs |
| Hardware profile and bounds | Fields, units and measurement rules |
| Windows persistence | Durability guarantees and tests |
| Receipts and knowledge | They use two RustedDuck stores; `UnifiedDatabase` could commit both together |
| 100 GB limit | All files of the store count, indexes included. Open: temporary files of a ranking, models and caches |
| Cancellation and permissions | Who may stop or start an operation |

## 8. E1 inference runtime contract `e1/1` (TC-010, 2026-12-30)

Fixed before the extraction; the extraction only moved the build unit. Package `crocmonster-runtime` (directory
`runtime/`) holds the sources CrocMonster compiled before (`engine.rs`, `tok.rs`, `sample.rs`, `e1.rs` with
`gguf.rs`, `vdot.rs`, `iqtables.rs`, `uniflags.rs`; moved from `tools/` into `runtime/src/` on 2026-12-30, git history kept):
one implementation, no fork, no copied kernel. The directory builds and passes its tests on its own (a copy of `runtime/`
alone, `cargo test --release --offline`: 6 passed, 1 ignored). CrocMonster re-exports
them as `crocmonster::{e1, engine, tok, sample}`, so every existing path still resolves. Dependencies of the runtime:
the standard library and `regex-automata` only (no RustedDuck). Standalone use: `cargo install --path runtime`, binary
`croc-e1 MODEL.gguf [--max N] [--program] < prompt`.

Stable surface (`crocmonster_runtime::e1`; additive changes keep `e1/1`, any other change needs `e1/2` and owner approval):

| Item | Contract |
|---|---|
| `NAME = "e1"`, `CONTRACT = "e1/1"` | backend and contract identity, part of every execution record |
| `PROGRAM_GRAMMAR` | regular language of the formalization programs; `generate` compiles it to a byte DFA |
| `backend_files(lib) -> Vec<String>` | files whose change invalidates stored states (the executable; `lib` ignored) |
| `Use {prompt, reused, generated, prompt_ms, gen_ms, conf}` | per-call usage: evaluated prompt tokens, reused prefix tokens, generated tokens, times, confidence |
| `Llm::load(lib, model, n_ctx, threads, batch)` | loads tokenizer and weights from one GGUF file; `lib`, `n_ctx`, `batch` ignored (reference-backend arguments), threads from the engine settings |
| `encode`, `count`, `piece`, `decode`, `is_eog` | tokenizer: text → ids, id count, bytes of one id, ids → text (lossy UTF-8), end-of-generation ids |
| `feed(toks) -> Result<Use>` | context becomes exactly `toks`: continue if the history is a prefix, else restore the longest snapshot that is a strict prefix, else start from zero; at least one token is evaluated; error on empty rest or deadline |
| `keep(toks) -> Result<Vec<u8>>` | keeps the state after `toks` as a snapshot (at most `CROC_SNAPS`, default 6, least recently used out) and returns its bytes |
| `state()`, `set_state(bytes, toks) -> bool` | state bytes of the current context; adopting bytes succeeds only if their position equals `toks.len()`, otherwise the context is reset and false returned. State bytes are valid only with the same `backend_files` content |
| `has_snap(toks) -> bool` | whether a snapshot for exactly `toks` is held |
| `generate(prompt, max, grammar, stop) -> Result<(String, Use)>` | `feed(prompt)`, then greedy decoding of at most `max` tokens; with a grammar every token keeps the text inside the language and end-of-generation is allowed only where the text is complete; `stop(text)` ends early; `deadline` ends prompt processing and generation |
| public fields | `n_vocab`, `hist` (evaluated ids), `snaps`, `total` (sum of `Use`), `deadline`, `want_conf` (false skips the confidence pass) |

Settings in the contract: `CROC_SNAPS`, `CROC_CHUNK` (prompt chunk, default 512), `CROC_ECACHE_MB`, `ENG_NTH` (threads,
default 4). Unset variables give the contract behaviour. All other `ENG_*` variables are research levers outside the
contract and may change. Not in the contract: `engine` and `tok` internals, the byte layout of states.

Checks: `cargo test -p crocmonster-runtime` (compile-time signature check of every item above, grammar compiles, engine
unit tests); CrocMonster builds against the re-export unchanged, its tests run unchanged. Non-regression of latency,
memory and output follows from identical sources and the identical release profile; it is checked by build and tests,
not by new model runs.
