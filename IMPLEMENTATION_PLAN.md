# CrocMonster Implementation Plan (CROC-001)

Status: **M1 done on Linux**, 2026-12-22. All later steps are proposals. It follows [REUSE_AUDIT.md](REUSE_AUDIT.md) and [INTERFACES.md](INTERFACES.md).

## 1. Smallest end-to-end foundation

A Rust program validates a small typed CrocIR program over bit vectors, runs it, stores the result with a receipt in RustedDuck, reopens the database and checks the digest.

```text
CrocIR program → validation → CrocALU → RustedDuck commit → reopen → digest check
```

This uses the existing `BitVector` and `DurableDatabase`. It tests ownership, execution and persistence without a model, tokenizer or GPU.

## 2. Order of work

| Step | Work | Depends on | Done when |
|---|---|---|---|
| M0 | Use RustedDuck `d80fcd0e` (newest, decided); set up the dependency; settle licence terms | owner decision on licence | A clean checkout builds against one named commit |
| M1 | Portable end-to-end foundation | M0 | All M1 checks below pass on Linux |
| M2 (deferred) | SSE2 backend in RustedDuck as handwritten assembly | M1, and a workload where bit operations dominate | Results equal portable Rust; path counters prove the native path ran; benchmark recorded |
| M3 | Durable storage on Windows in RustedDuck, then the Windows build | M1, a Windows test machine | M1 checks pass on Windows, including interrupted writes |
| M4 | Hardware profile, bounds and first CrocSelect rule | M2 | Selection works within limits and is compared with a fixed choice |
| M5 | CrocSymbol, CrocGraph and CrocAtlas over existing RustedDuck functions | M1 | Exact expansion and sourced candidates are tested |
| M6 | CrocCompile over existing code generation | M4 | Compiled and interpreted results are equal |
| M7 | Tokenizer, inference and attention contracts | M4, M5, model decision | One selected model has a reference result to test against |

The QICE and ACG audit must finish before any compression work. PhysalisMe stays offline and is not needed for M1–M6.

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

- **M2 is deferred.** Population count took less than 1 % of every stored execution, from 256 to 16 million bits. A faster kernel would not be noticeable there.
- **Interpreter copies removed.** It now borrows its inputs, which made it about six times faster at 16 million bits.
- **The next bottleneck is the SHA-256 input digest.** It takes over 90 % of a stored execution at 16 million bits. For small inputs, the durable write dominates. Changing the digest would change stored identities, so it needs a decision first. The assembly option of the current SHA-256 library was tested and not adopted: it gained only 10–26 %.
- **M3 is smaller than assumed.** RustedDuck and CrocMonster both pass `cargo check` for `x86_64-pc-windows-gnu`. What is missing is the durable database: positioned reads and a durable replacement of the manifest file. Nothing has been run on Windows.

## 4. Benchmark rules

- RustedDuck's existing performance gate applies to every new or changed kernel.
- Reuse the tuned RustedDuck paths. Do not add a second implementation in CrocMonster.
- Prove with path counters that the intended path ran; a correct result alone is not enough.
- Benchmark only after the correctness checks pass.
- Record the commit, CPU, compiler, build flags, input sizes, number of runs, median and spread.
- Compare M2 with portable Rust on the same machine. Report execution and persistence time separately.
- Keep a native backend only for input sizes where it is measurably faster.
- Get owner approval before publishing RustedDuck measurements.

No speed target is stated because no CrocMonster measurement exists.

## 5. Constraints kept

CPU first, x86-64 with SSE2 as the baseline, optional newer instructions, Linux and Windows, at most 100 GB persistent data, and RustedDuck as the only persistence engine. GPU, cloud, Python and MCP remain optional or offline.
