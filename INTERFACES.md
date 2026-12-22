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
| `Bounds` | limits for time, memory, disk and selection depth | CrocBounds |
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
| CrocCore | tokens, state → output, state | session state | no existing implementation |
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
| RAM and persistent data | How the Atlas and Graph indexes of a view join the memory account that already covers the whole store (REUSE_AUDIT.md, section 8) |
| Receipts and knowledge | They use two RustedDuck stores; `UnifiedDatabase` could commit both together |
| 100 GB limit | What counts: models, indexes, caches and temporary files |
| Cancellation and permissions | Who may stop or start an operation |
