# CrocMonster Reuse Audit (CROC-001)

Date: 2026-12-22. Architecture revision: `e3373d2`. Machine-readable results: [CAPABILITY_REGISTRY.toml](CAPABILITY_REGISTRY.toml).

**Result:** RustedDuck already provides most of the exact algebra, graph, retrieval, versioning and persistence that CrocMonster needs. The audit found no usable code for neural inference, tokenisation or attention. The audit is **not complete**; section 5 lists the gaps.

## 1. Scope and method

All 13 architecture documents were read in full. Sources were then compared by contract. RustedDuck modules were tested on 2026-12-22 with an existing release test binary, one module at a time. The binary was built in the same minute as commit `d80fcd0e`. No new build, full test suite, CI run or benchmark was started.

| Source | Revision | What was checked |
|---|---|---|
| RustedDuck | `d80fcd0e`, branch `integrate/tests-20261210` | Interfaces read, 26 module filters run, 0 failures |
| CogC | `0934376` | Source layout and schemas; tests not run |
| PhysalisMe | `448a3b1`; unmerged `7cb1bcc`, `8cd8aee` | Source structure; tests not run |
| PNP-001 | file hashes in the registry | Lean text of four files; not rebuilt |
| YM-001 | `577f0bc` | Register entries; not rebuilt |
| QICE, ACG | FruitStack-Eval `e28a9d75`, `projects/HutterPrize` | Documents and interfaces read, tests run, measured (section 7) |
| ACE | CherryMe, PlumMe | Handoff note only; it calls itself a proposal, not a release |
| ZOMBIE | `9cf6ad7` | README: a prompt-injection test harness, not an inference corrector |

## 2. Reusable capabilities

| Area | Existing owner | Status | Limit |
|---|---|---|---|
| GF(2) vectors, rank, kernels, affine counts, Gauss sums | RustedDuck `gf2` | validated | AND and popcount were missing; added on 2026-12-22 for M1 |
| GF(3) vectors | RustedDuck `gf3` | validated | At most 128 trits per vector |
| Exact tensor trains, repeated transitions | RustedDuck `tensor`, `composition` | validated | Integers only |
| Rational basis, Krylov closure | RustedDuck `basis`, `observable` | validated | Modules are private |
| Column encodings | RustedDuck `predicate` | validated | Integer columns |
| Weighted graphs, personalised PageRank | RustedDuck `graph` | validated | f64 scores |
| Hybrid and sparse retrieval | RustedDuck `hybrid`, `sparse_vector` | validated | HNSW is approximate |
| Context planning with C0–C5 | RustedDuck `version/context` | validated | Works on bytes, not tokens |
| Versioned store and durable SQL | RustedDuck `version`, `database` | validated | Durable database runs on Unix only |
| Native column kernels | RustedDuck `native` | validated | Needs AVX2 and BMI2; assembly built on Linux only |
| Native code generation | RustedDuck `native_jit` | implemented | Linux x86-64 only |

"Validated" means the module tests passed. It is no statement about speed.

This RustedDuck version has already been tuned. CrocMonster uses its optimised paths as they are and does not rebuild them. The audit runs checked results only; they did not record which internal path was taken.

## 3. Formal results

- **QuantumMorpher:** `VERIFICATION.txt` records a clean Lean run with standard axioms. This covers the source hash named there. The copy in PNP-001 is a different file and was not rebuilt.
- **T362 selection reconstruction:** the Lean text contains no `sorry` and no axiom declaration. No build log was checked, so it is listed as research-only.
- **YM weighted step:** the YM-001 register lists it as proved, conditional on Grover squaring (`REGISTER.md:247`).

No mathematical result was changed or reopened. These results supply contracts, not runtime code.

Some titles cited in the architecture differ from the PNP-001 files, for example T141, T368, T372 and T384. Check the source statement before relying on such a citation.

## 4. Architecture findings

**Relations.** AAC is the overall computation principle. MoA extends CrocSelect and CrocIR; it is not a second router. ASR corresponds to CrocSymbol, a contract over CogC CIR and CrocIR. ASA corresponds to CrocAttention inside CrocCore. CrocAtlas supplies candidates and evidence through RustedDuck, CrocSymbol and CrocGraph.

**Overlaps**

| Overlap | Resolution in [INTERFACES.md](INTERFACES.md) |
|---|---|
| Selection in CrocSelect, MoA, CrocLearn, CrocScheduler, PhysalisMe | CrocSelect decides; the others supply data or execute |
| Caching in CrocCache, ACG, ACE, RustedDuck | RustedDuck stores persistent state; components keep only rebuildable caches |
| Compression in QICE, ACG, CrocSymbol, CogC | Shared algebra stays in RustedDuck; each keeps only its own encoding policy |
| CIR, CrocIR, CrocALU IR | CrocIR is the only executable IR; CIR stays the context format |
| CrocMemory: knowledge layer in ARCHITECTURE.md, traffic control in CROCMEMORY.md | Name conflict; needs an owner decision |

**Cycles**

| Cycle | Break |
|---|---|
| CrocSelect → measurements → PhysalisMe → CrocSelect | PhysalisMe runs offline and publishes a versioned policy |
| CogC ↔ CrocCore through the tokenizer | One separate tokenizer contract used by both |
| CrocAtlas ↔ CrocGraph ↔ CrocSelect | Atlas and Graph return candidates and never call CrocSelect |
| CrocSymbol ↔ CrocIR | Symbols refer to IR hashes; CrocIR does not know symbols |

## 5. Gaps and blockers

1. **RustedDuck revision:** decided by the owner on 2026-12-22: use the newest version. That is `d80fcd0e` on `integrate/tests-20261210`. `main` (`ae0eddf3`) is one day newer but adds only a document and lacks 31 commits, including the native kernels.
2. **Licence:** no decision needed for now; the owner uses CrocMonster privately (2026-12-22). RustedDuck code must still not be copied into this public repository.
3. **Licences not detected:** PhysalisMe, PNP-001, YM-001, FruitStack-Eval and ZOMBIE. Settle this before any code is published for others.
4. **Windows and SSE2:** the durable database refuses to open on non-Unix systems. An SSE2-only build was not tested.
5. **QICE and ACG:** audited in FruitStack-Eval. Parts in PNP-001 were skipped at the owner's direction.
6. **Critical: contents stay in RAM.** See section 8.
7. **Spatial index:** no Morton, geohash, quadtree or R-tree code was found in RustedDuck or the research projects. `spatial.index` is therefore new. The Rust crates `morton-encoding`, `rstar` and `kiddo` were considered: the first fixes the number of axes at compile time, the other two build separate in-memory trees and give no stored cell address.
8. **Not confirmed:** strongly connected components, community detection and CPU affinity. Some text matches remain unexamined, so absence is not proved.
9. **Models:** BitNet b1.58 2B4T is the first reference (ARCHITECTURE.md, CROCEXTRACT.md). Qwen3-8B and Qwen3-30B-A3B are candidates. None is integrated.

## 6. Reuse decisions

| Decision | Capabilities |
|---|---|
| Adopt | GF(2), GF(3), tensor trains, graphs, retrieval, context planning, persistence |
| Extend the owner | AND and popcount, SSE2 kernels, narrow exports for private modules |
| Reference only | CogC Python, PhysalisMe, Lean sources |
| Kept as research capability | QICE, ACG (see section 7) |
| Hold | ACE |
| Build after approval | CrocIR, hardware profile, resource bounds, tokenizer, inference, attention state |

## 7. QICE and ACG

Both exist as working Rust code in the HutterPrize experiment. Their documents still describe them as never compiled. On 2026-12-22 the code was built and 45 of 46 tests passed. The one failure is an index error inside the external `cmix-rs` library, not in QICE or ACG.

Compressed size divided by original size (lower is better):

| Input | GF(2) tiles | QICE | ACG phrases | xz -9 |
|---|---|---|---|---|
| Architecture text | 0.934 | 0.934 | 0.810 | **0.277** |
| Rust source | 0.955 | 0.955 | 0.790 | **0.174** |
| Executable | 0.859 | 0.756 | 0.995 | **0.321** |
| 64-bit counter column | 0.238 | 0.210 | 1.000 | **0.066** |
| Bit matrix, rank 4 | **0.129** | **0.129** | 1.000 | 0.898 |
| Bit matrix, rank 16 | **0.504** | **0.504** | 1.000 | 1.000 |
| Random bytes | 1.002 | 1.002 | 1.000 | 1.000 |

Inputs were at most 1 MiB. The matrices were generated to have low rank in the tile layout, so they show the best case. The GF(3) extension never improved on QICE here. ACG was measured only as its phrase stage, not as a codec chain.

**Conclusion (storage only):** as a storage codec, QICE pays off for low-rank bit matrices, and plain GF(2) factorisation captured the same gain with less encoding time. For the other inputs, `xz` was smaller.

**What this does not show:** the table measures compressed size. It says nothing about computing directly on factors, composing operators, reusing shared structures or reading less memory. These uses were not measured, so QICE and ACG are not rejected for them.

**Owner decision (2026-12-22):** the evaluation is closed. A single QICE or ACG technique is examined again only when a concrete computation shows a possible advantage. Until then, CrocMonster uses the GF(2) functions in RustedDuck.

## 8. Critical blocker: the version store keeps its history in RAM

**State on 2026-12-22: solved for the store, not for the indexes of a view.** Since RustedDuck `c1810ded`, contents, version structures, history, the content directory and the digest lookup all stay in files and are loaded on demand. One account of 64 MiB covers them together with open transactions and versions since the last checkpoint. A second limit of 100 GB covers all files.

| Checked under a hard process limit of 80 MiB without swap | Result |
|---|---|
| Fixed allowance beside the account | 16 MiB, set before the test; independent of data and versions |
| 12, 1,032 and 16,392 versions | Heap after opening stays the same; every byte of the newest version is correct |
| 76 points at which the process was killed | Every acknowledged version recovered, every byte correct |
| Growth towards 100 GB | In progress; the store passed 4 GiB |

Compared with the previous revision, writing and opening became faster and random reads slower. Reads slow down further once the store is larger than the account.

**Still open:**

- `Knowledge::view` builds the Atlas and Graph indexes in RAM, outside the account. They grow with the number of segments, by more than the size of the indexed text.
- Each region of a map is stored as one object and rewritten as a whole. Regions grow with the map, so a large map will at some point no longer fit into a transaction.
- One batch must fit into the account. 8 MiB of text with two maps passed; 16 MiB was refused with an error and nothing was written. Split large imports.
- Processes were killed; loss of power was not tested.

The rest of this section describes the state before that change.

The 100 GB limit is a limit for persistent data. It must never require 100 GB of RAM. The current version store does not meet this.

| Finding | Source in RustedDuck |
|---|---|
| Every payload of every version is held in memory (`content: Vec<Arc<[u8]>>`) | `src/version.rs` |
| Opening reads the whole checkpoint and journal | `src/version/persistence/durable.rs` |
| Each transaction view admits at most 128 MiB of contents by default, so this is the present ceiling of the M5 store | `src/version/transaction.rs` |
| Measured: resident memory grew by two to four times the stored contents after opening | `examples/knowledge.rs --open` |

**What can be reused.** RustedDuck's SQL tables already do what the version store lacks: they open without decoding their pages, read pages by position, check them on first use and limit decoded pages with one budget (`src/database/storage.rs`). That budget admits pages but never evicts them. Spilling to disk exists for Arrow scans and GF(2) tensors. A bounded cache with eviction exists in `src/execution_cache.rs`.

**Consequence.** The next milestone lets the version store page its contents through these functions. It does not add a second storage engine.

**Not present in RustedDuck** (text search on 2026-12-22): rank/select, Elias–Fano, FM-index, compressed graph adjacency, learned indexes, Bloom filters. The Rust crate `webgraph` 0.7.0 (Apache-2.0 or MIT) is a candidate for large graphs; it has not been audited.
