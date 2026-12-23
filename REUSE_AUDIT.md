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

**State on 2026-12-23: solved for the store and for a view.** Since RustedDuck `c1810ded`, contents, version structures, history, the content directory and the digest lookup stay in files and are loaded on demand. One account of 64 MiB covers them together with open transactions and versions since the last checkpoint. A second limit of 100 GB covers all files of the store. The indexes of the Atlas and the Graph are now ordinary versioned objects in the same store and use the same account.

| Part | How it works now | Reused from |
|---|---|---|
| Atlas and Graph indexes | Sorted runs of fixed-size records in objects of at most 32 KiB (`src/runs.rs`), merged in bounded steps | RustedDuck versions, paging and recovery |
| Search | Branch and bound over the runs; reads only the parts it visits | Morton order of the former regions |
| Updates | Each transaction adds a run; no region is rewritten as a whole | |
| Import | `Knowledge::import` reads streams of any length and commits about every 10 MiB; a document appears only when it is complete | |
| Ranking | Edges and scores in temporary files, one block in memory | recurrence, dangling rule and stop rule of RustedDuck's PageRank |
| Old stores | Converted once when opened; an interrupted attempt starts over | |

**Two kinds of acceptance, kept apart**

| | Storage only (RustedDuck) | Whole CrocMonster process |
|---|---|---|
| Limit | 80 MiB for the process, no swap | the same |
| Size tested | 99.68 GB of files with 18.5 million keys | 5,000 to 5,000,000 segments; also two documents of 250,000 segments each |
| Memory | within the limit in writing, verified opening and audit | within the limit in import, search, sources, recall, ranking, reading and reopening |
| Correctness | every stored byte matches its SHA-256 checksum; every key of the last version occurs once and has the expected checksum | search finds the exact paragraph and all sources; documents equal byte for byte (all of them up to 500,000 segments, 2,000 of 100,000 at 5,000,000) |
| Killed processes | 76 points | 76 points during an import, 33 during the conversion of an old store |

**What made it faster, measured on an import of 500,000 segments (four runs, mean time ratio to the first bounded version: 0.52)**

| Change | Kind of gain |
|---|---|
| Count of a map comes from the catalogue of its index | computation and reads eliminated |
| A commit builds common parents in the version tree once per batch | computation eliminated: 70 % of the parent hashes for 4,096 keys in a tree of 100,000 |
| Whether a segment exists is asked of the small digest lookup first | data movement eliminated: about a third of all page reads |
| No repeated reads at commit when nobody else committed | computation eliminated |
| Reading a document finds segments through the content directory, in batches, and not through the version tree | data movement eliminated: 96 % of the tree page reads; one sixth of the read requests, one seventh of the time |
| Prefetching skips pages that the parent already loaded | administration reduced: 85 % fewer kernel calls |
| Prefetching in batches | unavoidable reads run in parallel; nothing is saved |

The first of these commit changes alone missed its prediction: it was expected to halve the time and saved about a quarter. Most page reads came from the existence check and not from the commit.

**Limits and open points**

- Searches in small stores that fit into memory are 8 to 24 times slower than with the former index in RAM. With 17,000 segments and eight axes, a linear scan is faster. In return, opening builds nothing.
- Memory stays constant with size, time does not. From 500,000 to 5,000,000 segments, adding a segment became about 6 times slower and a search about 13 times (alone on the machine). Measured: about 8 to 9 read requests per new segment instead of 1, most of them for tree pages. Likely explanation, not proven: keys are hashes, so new entries reach tree pages at random places that no longer fit into memory. Another page layout or larger batches could reduce this; neither was tested. That is later work.
- Three quarters of the requests of a search in the large store only locate blocks of the index.
- Short paragraphs need about 10 times their size on disk at 500,000 segments and 14 times at 5,000,000, because every segment has its own version entry and addresses, and each commit rewrites tree paths.
- Files are only appended. Merged runs and the pieces of an interrupted conversion are not reclaimed.
- Ranking needs temporary files of about 28 % of the store. The 100 GB limit does not count them.
- `Map::count` is exact because writers add no address twice. This holds for all writes through CrocMonster, not for direct writes to its objects.
- Earlier CrocMonster versions can open a store but do not maintain the new indexes. Do not write with them.
- Processes were killed; loss of power was not tested.
- The check of the 99.68 GB store rests on SHA-256. Equal checksums are cryptographic evidence, not an unconditional proof of equal bytes. Bytes were compared directly for a sample of 1,000 keys.
- The whole CrocMonster process was not run on a store of 100 GB; its largest store had 8.3 GB.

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
