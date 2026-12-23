# CrocMonster Implementation Plan

Status: **M1 and M5 done on Linux**, 2026-12-22. All later steps are proposals. It follows [REUSE_AUDIT.md](REUSE_AUDIT.md) and [INTERFACES.md](INTERFACES.md).

## 1. Smallest end-to-end foundation

A Rust program validates a small typed CrocIR program over bit vectors, runs it, stores the result with a receipt in RustedDuck, reopens the database and checks the digest.

```text
CrocIR program → validation → CrocALU → RustedDuck commit → reopen → digest check
```

This uses the existing `BitVector` and `DurableDatabase`. It tests ownership, execution and persistence without a model, tokenizer or GPU.

## 2. Order of work

| Step | Work | Depends on | Done when |
|---|---|---|---|
| M0 | Use RustedDuck `d80fcd0e` (newest, decided); dependency set up; licence deferred by the owner | done | A clean checkout builds against one named commit |
| M1 | Portable end-to-end foundation | M0 | All M1 checks below pass on Linux |
| M2 (deferred) | SSE2 backend in RustedDuck as handwritten assembly | M1, and a workload where bit operations dominate | Results equal portable Rust; path counters prove the native path ran; benchmark recorded |
| M3 | Durable storage on Windows in RustedDuck, then the Windows build | M1, a Windows test machine | M1 checks pass on Windows, including interrupted writes |
| M4 | Hardware profile, bounds and first CrocSelect rule | M2 | Selection works within limits and is compared with a fixed choice |
| M5 (done) | CrocSymbol, CrocGraph and CrocAtlas over existing RustedDuck functions | M1 | Exact expansion and sourced candidates are tested |
| M8 (done, accepted 2026-12-23 with limitations) | Adaptive storage: contents, versions and all indexes under one fixed memory budget | M5 | A store several times larger than the budget opens, answers and survives crashes; resident memory stays within the budget |
| M6 | CrocCompile over existing code generation | M4 | Compiled and interpreted results are equal |
| M7 | Tokenizer, inference and attention contracts | M4, M5, model decision | One selected model has a reference result to test against |

QICE and ACG are not used in M1–M5. Only their storage compression was measured; see [REUSE_AUDIT.md](REUSE_AUDIT.md), section 7. PhysalisMe stays offline and is not needed for M1–M6.

## 3. First milestone: M1

**Work order**

| Field | Content |
|---|---|
| Capabilities | `ir.croc`, `algebra.gf2.and-popcount`, `algebra.gf2.bitvector`, `persistence.durable-sql` |
| Operations | XOR, AND, population count; Hamming distance is XOR followed by population count |
| Extend in RustedDuck | AND and population count on `BitVector` |
| Create in CrocMonster | One Rust crate with CrocIR types, validation, an interpreter and one example |
| Not included | Native kernels, selection, threads, model code |

**Checks**

1. Operations match a simple bit-by-bit test implementation for widths 0, 1, 63, 64, 65 and larger random widths.
2. Different widths and invalid operand types return errors.
3. The same program always has the same content hash.
4. Result and receipt are committed together and match after reopening.
5. A failed run leaves no result or receipt.

**Resource contract:** single process, no network, no Python. Memory grows linearly with input and program size, and the caller sets both limits.

**Result (2026-12-22):** all five checks pass. AND and population count live in RustedDuck on branch `crocmonster/gf2-and-count` (`c2b7ddea`), which builds on the newest version. In an extra test, eight writer processes were killed at different points and no acknowledged result was lost. Power loss was not tested.

```sh
export CARGO_NET_GIT_FETCH_WITH_CLI=true   # access to the private RustedDuck repository
cargo test --release
cargo run --release --example foundation -- /tmp/foundation.db
```

**What the baseline changed (2026-12-22, two runs of `examples/baseline.rs`)**

- **M2 is deferred.** Population count takes about 1 % of a stored execution or less up to 1 million bits, and about 2–3 % at 16 million bits. A faster kernel would hardly be noticeable.
- **Interpreter copies removed.** It now borrows its inputs, which made it about six times faster at 16 million bits.
- **Input digests now use BLAKE3 instead of SHA-256.** At 16 million bits, the digest had taken over 90 % of a stored execution. It is now about six times faster, and the whole execution two to three times. It uses the Rust-only variant, which also runs on SSE2. For small inputs, the durable write still dominates.
- **M3 is smaller than assumed.** RustedDuck and CrocMonster both pass `cargo check` for `x86_64-pc-windows-gnu`. What is missing is the durable database: positioned reads and a durable replacement of the manifest file. Nothing has been run on Windows.

## 4. Second milestone: M5

**Path:** document → segments (symbols) → typed relations → addresses in a map → candidates → exact original. One batch is one atomic RustedDuck version. Research-document retrieval is the first benchmark of this path. It is not the goal of CrocMonster.

**Verified:** all four symbol classes return exactly after reopening, and a stored program still runs. Old versions stay recoverable. Changed content retires its old addresses and relations. A refused batch changes nothing. Eight killed writers left only whole batches.

**Measured** on two corpora: 365 research documents (7.8 MB, private) and 600 Markdown files from public Rust packages (4.5 MB). Each used 500 queries built from the words of one wanted segment. The table shows how often that segment was among the first ten.

| Method | Research, long query | Research, 3 words | Packages, long query | Packages, 3 words |
|---|---|---|---|---|
| Atlas alone | 4 % | 0 % | 5 % | 0 % |
| Atlas + graph | 4 % | 0 % | 5 % | 0 % |
| RustedDuck text index | 99 % | 89 % | 99 % | 89 % |
| Text + graph | 99 % | 89 % | 99 % | 89 % |
| Text + atlas | 98 % | 83 % | 98 % | 79 % |
| Text + atlas + graph | 99 % | 89 % | 99 % | 89 % |

| Prediction made before measuring | Result |
|---|---|
| Atlas faster than a scan of the same grid: over 20 times with 2 axes, under 5 times with 8 | Confirmed: 22–29 and 3.6–4.4 times |
| Atlas finds about 30 % within ten | Wrong: 4–5 % |
| Atlas or graph improves text retrieval by less than 2 points | Confirmed: no gain, and adding the atlas costs up to 10 points |
| Stored bytes below twice the text | Confirmed: 1.5 and 1.8 times |
| Every candidate names its exact source range | Confirmed for all 28,850 ranges |
| Opening loaded all contents into RAM | Fixed: contents are paged. Version structures and indexes still grow in RAM; see [REUSE_AUDIT.md](REUSE_AUDIT.md), section 8 |

**What follows**

- The text index stays the first choice for finding known text.
- **CrocAtlas stays** (owner decision, 2026-12-22). Its spatial index is exact and was 4 to 29 times faster than a scan.
- The weak part is the simple `lexical-v1` mapping from words to eight axes. Finding coordinates with real meaning is a separate research problem, planned for later with CrocCore and PhysalisMe.
- The graph is used for relations and sources. This test does not measure tasks that need related rather than known passages.
- These results do not rule out maps for navigation or for selecting operators and experts.

```sh
cargo run --release --example knowledge -- <text directory> <new directory>
cargo run --release --example knowledge -- --open <that directory>
```

## 5. M8, adaptive storage (closed)

100 GB of persistent data must not need 100 GB of RAM. This extends CrocMemory and RustedDuck; it is not a new engine.

**State:** the store, the Atlas, the Graph, imports and ranking all work within one memory account of 64 MiB. The whole process passed its tests under a hard limit of 80 MiB without swap, up to 5,000,000 segments. Memory stays constant; imports and searches slow down in large stores. The store alone passed at 99.68 GB. The owner accepted M8 on 2026-12-23. Not verified: the integrated process at 100 GB, power loss, and execution on Windows. Details and limits: REUSE_AUDIT.md, section 8.

1. **First:** page version contents on demand, using RustedDuck's paged table storage and one memory budget with eviction. Keep transactions, crash recovery and old stores readable.
2. **Then, each only if a measurement shows a benefit:** cache admission (TinyLFU), compression of cold contents, deltas between versions, prefetching, filters against needless reads.
3. **Research candidates:** Elias–Fano and rank/select for postings and references, WebGraph for large graphs, PGM or RadixSpline for sorted keys, buffered persistent trees for versions.

The owner has authorised changes to RustedDuck for this. Foundational functions belong there and not in CrocMonster.

**Order after that:** neural basis with BitNet as the first reference, Mixture of Arts, the adaptive inner language with executable operators, and self-optimisation. Sparse attention, executable knowledge and Adaptive Algebraic Computing remain the long-term goals; retrieval is one capability among them.

## 6. Benchmark rules

- RustedDuck's existing performance gate applies to every new or changed kernel.
- Reuse the tuned RustedDuck paths. Do not add a second implementation in CrocMonster.
- Prove with path counters that the intended path ran; a correct result alone is not enough.
- Benchmark only after the correctness checks pass.
- Record the commit, CPU, compiler, build flags, input sizes, number of runs, median and spread.
- Compare M2 with portable Rust on the same machine. Report execution and persistence time separately.
- Keep a native backend only for input sizes where it is measurably faster.
- Get owner approval before publishing RustedDuck measurements.

No speed targets are stated yet.

**Energy is a permanent cost dimension** (owner, 2026-12-23), next to time, memory and data movement. Each benchmark records:

| Quantity | Rule |
|---|---|
| Execution time and CPU time | always measured, reported separately |
| Average power | only where the machine exposes a counter |
| Energy per completed equivalent task | same input, same checked output |
| Energy saved against the baseline | measured, or marked as a conditional estimate |
| Energy of discovery, transformation, verification and execution | one value each, and the total |

- CPU package energy (for example RAPL) and energy of the whole system are different quantities. State which one was measured; never derive one from the other without saying so.
- **Development machine (checked 2026-12-23):** a KVM guest. The RAPL modules are loaded, but there is no `powercap` RAPL domain, the `power` device of `perf` has no events, and there are no power sensors and no IPMI. Neither package nor system energy can be measured here.
- **Conditional estimate where nothing can be measured:** if both variants draw the same average power per busy core, the energy ratio equals the CPU time ratio. Wide vector units can break this assumption. Report the ratio as "estimated, equal power assumed" and never in joules.
- Finished M8 tests are not repeated for energy values.

## 7. Constraints kept

CPU first, x86-64 with SSE2 as the baseline, optional newer instructions, Linux and Windows, at most 100 GB persistent data, and RustedDuck as the only persistence engine. GPU, cloud, Python and MCP remain optional or offline.
