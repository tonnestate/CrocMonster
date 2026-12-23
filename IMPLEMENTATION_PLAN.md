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

## 8. Q1: exact computation avoidance over GF(2)

**Question:** `y = A x` for one matrix and many vectors. Which work disappears through an exact rewrite, and from how many products on does it pay, with all costs counted? Code: `src/linear.rs`, experiment: `examples/avoid.rs`.

| Step | What was done |
|---|---|
| Discover, abstract | A matrix of low rank has the form `A = U V + R` with few ones in R. An elimination finds it and stops as soon as the rank leaves no gain |
| Transform, select | Four forms: dense, table over 4 or 8 columns, factors. A cost model, calibrated once per machine, chooses |
| Verify | Factors are multiplied out and compared with every bit of A; every output is compared with the dense form |
| Reuse | Factors are stored in RustedDuck and read back; all bit operations are RustedDuck's existing kernels |

**Results** (2026-12-23, one core, single vectors; synthetic matrices with 1024 to 8192 rows; two valid runs of 7 matrices each, 15 samples per value):

- **Exactly low rank, no noise (10 matrices, rank 16 to 480):** a product is 3.6 to 84 times faster than the best form without factors. Search, verification, storing and loading are paid back after 86 to 1,246 products. Measured over the whole path, the rewrite loses at a quarter of that number (ratio 0.12 to 0.41) and wins at four times it (1.2 to 6.3).
- **Low rank with few changed bits (2 matrices):** 10 % faster in one case, not selected in the other. The changed bits spread through the elimination and fill R.
- **Random matrices (2):** no factors found. The search stopped after the cost of about 60 products.
- **Rejected:** tables for U and V on top of the factors. They were 1.3 to 22 times slower than the factors alone in all six cases, so the form was removed.
- **Not reached:** the cost model had to be within 20 % for 80 % of the predictions. It reached 64 %, and 67 % on new matrices after one correction. Dense and factored forms were mostly within the limit; the tables were not. The choice was still the fastest form in 13 of 14 cases, and 5 % off in the other.

**Second round: many vectors at once** (2026-12-23, two runs with different matrices, code `ffc6a9c`; a batch of B vectors is an n x B bit matrix):

- **Strongest batched reference:** the method of M4RI (lookup tables per group of rows, kept in cache) on RustedDuck's AVX2 XOR, without Strassen. It beats the best single-vector form only at B = 4096, by 1.8 to 3.7 times; at B up to 1024 it is slower, because narrow rows cost a whole call each.
- **Batching does not remove the gain:** factors beat that reference at every batch size from 64 to 4096, by 3.6 to 58 times at B = 4096 (predicted from call counts: 3.0 to 40 times).
- **Few changed bits become cheap:** the noisy matrix that gained only 9 % one vector at a time gains 20 to 28 times in batches, since each entry of R costs one XOR for all B vectors.
- **Factors themselves** gain from batching only from about B = 1024; below that, one vector at a time is faster. The choice of form therefore depends on B.
- **Layout:** converting separate vectors into the batch layout (bit by bit, not optimised) cost more per vector than a batched product with factors. The batched gains hold for data already in that layout.
- **Predicted in advance, on new matrices:** the model now also predicts search, verification, storing and loading, and the break-even. Of all predictions, 64 % and 79 % were within 20 % (required: 80 %). Causes: the calibration varies by up to 40 % between runs on this shared machine; the search is underestimated by 22 to 50 % because allocations per row are not modelled; loading varies with the file system; tables remain hard to predict.
- **Decisions were right:** in all 12 new cases the decision taken from the predictions alone was correct. In the 10 cases with factors, the whole path was slower at a quarter of the predicted break-even and faster at four times it; both random matrices were rejected.

**Third and fourth round: real M4RI, PLE, a better model** (2026-12-23; M4RI built from source only as a measuring tool, no code taken):

- **Against M4RI itself:** M4RI's multiplication is 1.7 to 2.3 times faster than CrocMonster's own batched reference. Batched factors still beat it: 2.0 to 34 times at 4096 vectors, 3.4 to 10.7 times on new matrices at 1024 vectors. All results agreed bit for bit.
- **Algorithm, not implementation:** inside M4RI, U (V X) is 4 to 48 times faster than A X. The gain comes from the algebra. CrocMonster's factored form is 1.4 to 1.9 times slower than the same computation in M4RI, which leaves room in the implementation.
- **PLE decomposition for finding the rank:** cheaper than the own search only for an exact rank above about 100 (up to 3 times). It is more expensive for low rank and 25 times more expensive for a random matrix, since it cannot stop early. For matrices with a few changed bits it finds only the full exact rank. It was therefore not adopted.
- **Model:** the calibration now warms up first; the variation between runs came from the grid row measured first. The one-time costs are fitted to earlier measurements only. They improved from 33 to 52 % of predictions within 20 % to 74 %, and batched execution reached 85 %. A further calibration point at the size of the L3 cache did not help the tables.
- **Accuracy still missed:** on 12 new matrices, 70 % and 72 % of all predictions were within 20 % (required: 80 %). Causes: tables accessed at random over several MiB are overestimated by up to 100 % on this shared machine; the break-even inherits that error; the number of entries of R in a matrix with changed bits is random, because a changed bit in an early basis row spreads into about half of the later rows.
- **Decisions:** taken from the predictions alone, they were right in 38 of 42 whole-path tests at 0.25, 0.8, 1.25 and 4 times the predicted break-even. All four wrong ones were at 0.8 times, where the transformation already paid off earlier than predicted.

**Status:** the transformation is proposed automatically, quantified in advance including one-time costs, and its total cost beats the strongest measured reference. The quantitative accuracy required was missed in four runs, and no third party has checked the results yet. Q1 is therefore not complete.

**Limits**

- The matrices were made to have low rank. Whether matrices of real workloads do is not shown.
- The reference is the best of three own forms. M4RI was measured with SSE2 on one thread; it was not tuned further.
- **Energy:** not measurable on this machine. In every form, processor time equals execution time within about 1 %, so per product the estimated energy ratio equals the speedup if both forms draw equal average power. This is a conditional estimate for the processor, not a statement about the whole system.
