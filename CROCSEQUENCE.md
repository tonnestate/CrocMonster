# CrocSequence — Algebraic Reduction of Sequential Dependencies

**Version 1.0** — Companion to ARCHITECTURE.md v1.5, CROCMEMORY.md and DEVELOPMENT.md.

## 1. Objective and ownership
Reduce sequential critical paths by eliminating redundant operations, composing structured transitions, sharing equivalent states and parallelizing independent work. CrocSequence is a functional interface over existing CrocIR, CrocALU, CrocStream, CrocScheduler, CrocBounds, QICE, ACG and PhysalisMe capabilities, not a second execution engine. Maintain CPU-only Rust/assembly execution, SSE2 fallback, single persistence in RustedDuck and the 100 GB deployment limit.

## 2. PNP reuse-first inventory
Audit historical research identifiers T141 (recursive elimination), T270.6 (internal transformation cancellation), T316 (algebraic absorption), T348/T349 (shared-DAG streaming), T350 (reverse reconstruction), T363–T368 (recursive contraction), T371 (residual-state compression), T384 (affine recombination), TSP Fast-Forwarding and Space-Lifting, and Lighthouse support-graph reduction. These are historical leads from prior discussions, not newly verified source-level results. Locate exact files, commits, theorem statements, hypotheses, tests and licenses before reuse. No assumption of a general P=NP resolution or universal efficient sequential elimination is permitted.

## 3. Structured fast-forwarding
For a fixed transition x_(t+1)=F(x_t), investigate compact representations of F composed with itself. For linear transitions x_t=A^t x_0, repeated squaring uses O(log t) matrix multiplications, not necessarily O(log t) scalar work. Compare against t matrix-vector products; include representation growth, coefficient bit complexity, memory traffic and preprocessing. Exploit diagonal, sparse, low-rank, invariant-subspace and other certified structure where available. Nonlinear composition may grow exponentially. Apply only when total measured or bounded cost improves.

## 4. Affine composition and parallel scan
Represent a known affine transition by (A,b), acting as x -> Ax+b. Define ordered composition (A2,b2) star (A1,b1) = (A2*A1,A2*b1+b2). This is associative in exact arithmetic. Balanced reduction computes the final composition with O(n) compositions and O(log n) parallel composition depth; a work-efficient prefix scan can recover all prefixes with comparable asymptotic composition work and depth. These bounds count composition operations, not their internal cost. Transition parameters must be available independently of unresolved recurrent states. Floating-point reassociation changes rounding; enforce numerical contracts. Prefer compact diagonal or structured operators where composition remains cheap.

## 5. Shared-DAG and demand streaming
Use CrocIR dependency graphs and ACG canonical shared structures to identify equivalent subcomputations. Evaluate only nodes required by requested outputs; propagate demands backward and execute dependencies forward. Memoize pure operations under keys containing input state, operator semantics, versions and relevant numerical context. Preserve effects, randomness, aliasing and observable ordering. Historical T348/T349 discussion reported 372 -> 284 -> 139 bytes and 30 steps -> 22 signatures; these figures are unverified historical experiment leads, not CrocMonster benchmarks. Audit fixtures and measurement definitions before citing as established evidence.

## 6. Algebraic cancellation and absorption
Use exact guarded identities, such as F3 composed with G inverse composed with G composed with F1 = F3 composed with F1, on domains where the inverse identity holds. Investigate T270.6, T316, Möbius cancellation, interface reduction and bounded equality saturation through the existing CrocIR optimizer. Prove preservation of observable outputs, effects and numerical contracts. Do not remove normalization, nonlinearities or quantization operations without equivalence or explicit approximation validation.

## 7. Residual compression, lifting and reconstruction
Investigate T371 residual-state equivalence, T384 affine recombination under its actual hypotheses, T350 reverse reconstruction and TSP Space-Lifting. A compressed state must preserve all future observable behavior relevant to its contract. Lifting may increase dimension and transfer cost; account for consistency constraints, construction and reconstruction. Apply Lighthouse support reduction to appropriate linear graph operators with certified support conditions. Do not assume arbitrary solution sets or neural states admit affine representations. Preserve exact reconstruction where required.

## 8. Work, span and resource bounds
Track total work W, critical-path span S, memory traffic D_h per hierarchy boundary and peak live state. On p ideal processors, execution time is at least max(W/p,S) in consistent unit-cost models; real execution also incurs memory, synchronization and scheduling costs. Compare original and transformed plans including compilation, search, composition, reconstruction and cache invalidation. Historical T350 discussion reported approximately 4.19 million transformations on planted120; T368 reported a structure-dependent O(n^3 * 2^rho) bound. Audit exact statements and experiments before relying on them. Polynomial local steps do not establish polynomial total work. A logarithmic bound on rho would make that stated expression polynomial, but must be established for the target family.

## 9. Neural recurrence versus autoregressive decoding
Distinguish known-input sequence processing (prefill or training), recurrent state updates and generation of unknown future tokens. Parallel scans may accelerate suitable known-input recurrences. Autoregressive generation depends on previously selected tokens; associativity of internal operators does not eliminate this dependency. Investigate speculative decoding and lookahead candidates with target-model verification; preserve greedy outputs or target sampling distribution according to the decoding contract. Account for draft cost, acceptance rate, rejected work and KV traffic. Do not claim arbitrary exact token skipping or transfer SSM results directly to pretrained transformers. Architecture changes require compatible checkpoints or validated adaptation.

## 10. Scientific research inventory
- Parallelizing Linear Recurrent Neural Nets: https://arxiv.org/abs/1709.04057
- S4: https://arxiv.org/abs/2111.00396
- S5: https://arxiv.org/abs/2208.04933
- Mamba: https://arxiv.org/abs/2312.00752
- Mamba-2: https://arxiv.org/abs/2405.21060
- Gated Delta Networks: https://arxiv.org/abs/2412.06464
- Lookahead Decoding: https://arxiv.org/abs/2402.02057
- Speculative Decoding: https://arxiv.org/abs/2211.17192
Audit primary papers, implementation licenses, scan algebra, hardware assumptions and numerical behavior. Accelerator benchmarks are not CPU performance evidence. Reuse shared scan and algebra kernels rather than implementing each paper independently.

## 11. Adaptive execution and validation
CrocIR identifies dependencies and candidate rewrites; QICE/PNP supply applicable reductions; CrocALU executes shared composition kernels; ACG shares states; CrocStream performs bounded demand evaluation; CrocScheduler selects worker counts and plans; PhysalisMe searches admissible alternatives; CrocBounds and Lean validate applicable identities and resource bounds. RustedDuck persists versioned validated plans and measured profiles. Use CrocSHAP only as a diagnostic under defined utility games. Fall back to reference sequential execution when assumptions fail or optimization costs exceed benefits.

## 12. Benchmark gates and status
Start with scalar and affine recurrences, structured matrix powers, shared DAGs and cancellation fixtures. Compare sequential reference, parallel scan, fast-forwarding, demand streaming and combined plans under equal semantics. Test dense composition growth, noncommutative order, floating-point error, nonlinear transitions, state-dependent routing, shared effects and adversarial cache misses. Measure total work, span, wall time, bytes transferred, peak RAM, preprocessing, amortization, CPU scaling and output fidelity. For neural workloads separate prefill and decode, report speculative acceptance and end-to-end verified throughput. Audit historical PNP sources before implementation. This document specifies research and integration contracts only; no source audit, native implementation, general sequential-dependency elimination or performance improvement is established. No new code, database or CI.
