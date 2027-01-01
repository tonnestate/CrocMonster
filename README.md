# CrocMonster

**Mathematics First. Assembly Last. Hardware Limits as Reference.**

## The product (TC-008, 29 December 2026)

CrocMonster is one installable program: a customized Qwen3.6-35B-A3B system on the own CPU inference engine E1, with
RustedDuck (Rust database technology; upstream engine plus our exact mathematical kernels) embedded as its computing,
knowledge and memory layer. No Python, no separate inference backend, no external service is required.

Architecture: **CrocMoA — Mixture of Arts** ([CROCMOA.md](CROCMOA.md)), computation principle **Adaptive Algebraic Computing (AAC)**.
Unlike a mixture of neural experts, each request is routed across deterministic algorithms, algebraic and symbolic procedures,
database operations, stored verified capabilities, a knowledge graph with document segments, adaptive symbol compression and,
only where needed, the neural model. Which art runs where: [INTEGRATION.md](INTEGRATION.md).

```
./install.sh                     # cargo build --release --locked, installs ~/.local/bin/crocmonster, initializes the data dir
CROC_WEIGHTS=/path/Qwen3.6-35B-A3B-GQ3T.gguf ./install.sh   # also provisions the supported weights (sha256 checked)
crocmonster serve --model Qwen3.6-35B-A3B-GQ3T.gguf    # web app + API on http://127.0.0.1:8098/
crocmonster serve                # without weights: exact math, learned programs, dictionary, knowledge
crocmonster ask "Wie viele Primzahlen gibt es zwischen 10 und 30?"
crocmonster ask "Nenne ein Synonym für fröhlich"      # dictionary route, no model call
crocmonster import-lexicon openthesaurus.txt --source openthesaurus   # optional synonym sets (LGPL, not shipped)
crocmonster models               # weights found in <data>/models
crocmonster assess changes.csv   # incremental reassessment after observation changes (RustedDuck dependency graph)
```

Requests are first matched against native intents (`src/intent.rs`): grammar patterns compiled into one DFA, typed
slots, explicit parameter contracts, a question back when a request is ambiguous; the matched capability runs exactly in
RustedDuck. `crocmonster levels` shows what each knowledge level (L0–L4) holds.

Ordinary word problems (distances, durations, rates, prices, proportions, percentages, amounts that are added or taken
away) are composed without the model: every number takes its unit, units act as types, and the program runs only when
exactly one well-typed reading exists ("Ein Becken fasst 330 Liter und enthält bereits 60 Liter …" → 30 Minuten, 0 model
calls). Several readings lead to a question back, not to a guess. Equivalence of two programs is decided exactly with
its domain (exact, conditional on named conditions, different) and never inferred from sample points. Persisted
inference states are stored as shared, verified blocks with a byte budget.

The model is optional and loads on its first neural use (`CROC_PRELOAD=1` loads it at start). Dictionary questions
(synonym, antonym, definition, translation, plural, declension, tense) are answered from local lexical tables; a missing
word is fetched once from Wiktionary and stored with its source.

Data directory (`--data`, `$CROC_DATA`, default `~/.local/share/crocmonster`): `cap/` verified capabilities, `mem/`
knowledge and conversation memory, `state/` persisted inference states, `models/` weights (separate files), optional
`api.key` (bearer key for the API; the web app itself is served without key and is meant to sit behind the operator's
access control). API: `POST /v1/chat/completions` (OpenAI-compatible; `croc_events: true` streams status, reasoning and
answer events and reports route, sources, steps, model calls, tokens, CPU time and peak memory), `GET /health`,
`POST /tokenize`.

Every request takes the cheapest correct path and stops there: stored answer (memo) → verified capability → exact
expression → native intents → typed word problem → operation dictionary (RustedDuck SQL, 0 model calls) → dictionary →
formalization under a grammar with two agreeing programs executed in RustedDuck (else abstention; skipped for long inputs)
→ knowledge store or web retrieval (extractive without model) → supplied document (retrieved segments only, every number
checked against the text) → model without reasoning → bounded reasoning. Default budget: 5 model calls, 300 s per request.
Settings live in `<data>/config.env` (written once by `install.sh`: port, bind address, budget). The mechanisms and their sources are listed
in `INTEGRATION.md`; third-party notices in `THIRD-PARTY.md`. RustedDuck stays an independent product and
is used here through its public crate interface.

TC-008B (29 December 2026) recombined existing RustedDuck capabilities into the product instead of adding algorithms: facts
and document segments are ranked by RustedDuck BM25 over decoded text; `crocmonster assess` reassesses operating-state
memberships incrementally on RustedDuck's dependency graph and states whether a new decision is required or the evidence is
insufficient (`Unknown`); the context compiler receives verified procedures and never merges statements that differ in a
number or a negation; cheap requests are answered between generated tokens, identical concurrent requests are computed once.
Details, correctness conditions, evidence and what is unmeasured: INTEGRATION.md, section TC-008B.

## Current development status — 1 January 2027

CrocMonster remains a local, CPU-only system combining the Qwen3.6-35B-A3B language model, its native Rust E1 inference
engine, and RustedDuck as the persistent computation and knowledge layer. The following updates supplement the 29 December
product description. Results are project measurements, not independently reproduced benchmarks.

| Completed work | Evidence and scope |
|---|---|
| Exact operational assessment (30 December) | 361,201 demand pairs reduced to 88 observational membership classes; 375 changed slots in unchanged classes required no policy reevaluation. The 66-scenario, 26,001-row operational benchmark matched the reference in 0.23 s (single run, zero per-state policy evaluations). |
| Input language and typed calculations (30–31 December) | Eight supported input languages using Lingua; exact numeric reading, including fractions. Translation of arbitrary input before inference was not adopted after quality failures; optional stored-fact translation and guarded linguistic preprocessing are separately documented. |
| Persistent strategy learning (31 December) | Existing RustedDuck execution learner connected to exact plan choice with versioned rollback and observable decisions. No speed-up claimed: the measured workloads did not offer admissible competing plans. |
| Web knowledge reuse (31 December) | The first model-free lookup stored and linked source text; a repeated lookup reused the stored knowledge (6.2 s → 0.02 s, one example, zero model calls). Local search peer throttling, crawler limits and the optional rendering path remain documented limitations. |
| E1-A1: exact CPU kernel optimisation (1 January) | Q8_0 kernel throughput 13.7 → 19.0 GB/s (+39%); median end-to-end decode 2.249 → 2.371 tok/s (+5.4%); CPU time −5.4%, with byte-identical tested greedy output. |

**E1-A1 is implemented** in [commit fa193c4](https://github.com/tonnestate/CrocMonster/commit/fa193c48df158004b226f18bb0b7e262f3edce52).
Inspired by the publicly documented CPU kernel design patterns in Google's [XNNPACK](https://github.com/google/XNNPACK),
the implementation preconverts activation scales and shares activation loads between two weight rows. It introduces no
additional runtime dependency or weight format. The reported tests found zero mismatches across 665,600 rows in both AVX2
and SSE2 kernel paths; the complete SSE2 generation test remains outstanding.

The next authorised step, **E1-A2**, is native FP16 storage of already FP16-rounded key/value cache values.
Its expected KV payload reduction is 50%, not a measured reduction of total process memory. No A2 implementation or result
is claimed at this checkpoint. The 10/20 tok/s targets and 50% resource-reduction objective remain research targets;
the A1 result does not establish them.

Detailed methods, limits, negative findings and further evidence: [INTEGRATION.md](INTEGRATION.md).

## Vision: powerful artificial intelligence without GPUs

CrocMonster aims to build a capable artificial intelligence system that runs entirely on ordinary CPUs, without requiring GPUs, specialised AI accelerators or cloud computing infrastructure.

Rather than relying primarily on larger models and more powerful hardware, CrocMonster seeks to increase intelligence per unit of computation by combining neural inference, mathematical reasoning, persistent knowledge, symbolic representations and verified adaptive execution.

The long-term objective is to approach the mathematical and physical efficiency limits of existing hardware: eliminate unnecessary calculations, avoid redundant data movement, reconstruct information when cheaper than retrieving it, and reuse validated knowledge instead of repeatedly computing the same results.

The AI system is the primary objective. The underlying optimisation architecture is also intended to benefit other software across the FruitStack ecosystem through shared computational kernels, storage and execution capabilities.

A reduction of 50% in resource consumption per equivalent task is an illustrative research ambition, not an established universal result or a performance guarantee.

CrocMonster is being developed as a CPU-native research system for verified adaptive computation. Its objective is not merely to accelerate existing computations, but to identify which computations can be avoided, transformed, reconstructed or replaced by previously validated knowledge.

### Beyond conventional token processing

Future research will investigate whether reusable linguistic structures, grammatical lexicons, symbolic knowledge, compiled mathematical functions and valid model-specific intermediate states can reduce redundant token processing. These are research directions, not implemented capabilities. Context dependence, positional information and model semantics must be preserved. The existing milestone sequence remains unchanged.

## Research objective

CrocMonster investigates the relationship between mathematical necessity, computational representations, memory traffic and physical execution costs. It aims to combine algebraic transformations, persistent knowledge, bounded-memory execution and hardware-aware optimisation in a single verifiable research architecture.

The central question is:

> Which computations are mathematically avoidable, and can a system discover, predict, execute and independently verify the net benefit of avoiding them?

## Architecture

| Capability | Role |
| --- | --- |
| CrocIR | Shared mathematical and operational semantics |
| CrocBounds | Mathematical bounds and calibrated cost models |
| CrocSelect / PhysalisMe | Adaptive strategy selection and optimisation |
| CrocMemory | Budgeted memory management and reconstruction |
| RustedDuck | Persistent knowledge, storage and validated strategies |
| CrocCore | Native neural inference research |
| CrocTune | CPU-native model adaptation research (Q5; planned capabilities) |
| CrocAtlas / CrocGraph | Spatial and relational knowledge structures |

The intended research cycle is:

**Discover → Abstract → Compose → Transform → Predict → Verify → Execute → Measure → Validate → Reuse**

Correctness is a hard constraint. Optimisation decisions must account for discovery, transformation, verification, storage, retrieval, execution and amortisation costs.

## Engineering constraints

- Native Rust and assembly; x86-64 SSE2 baseline with hardware-specific dispatch.
- Windows and Linux compatibility.
- CPU-only execution as the primary AI deployment target; no GPU or cloud dependency required.
- Target persistent deployment footprint: at most 100 GB (decimal), including required persistent artifacts.
- M8 storage target: 64 MiB of managed memory plus a fixed 16 MiB runtime allowance, tested under an 80 MiB operating-system memory limit without swap.
- Reuse existing capabilities rather than duplicate storage engines or computational components.

## Research roadmap

| Milestone | Objective |
| --- | --- |
| M8 | Closed; accepted with documented limitations (`EVIDENZ`) |
| Q1 | Provisionally frozen; independent acceptance outstanding. First results: [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md), section 8 |
| Q2 | Completed: hardware profiling and adaptive selection; D4 rejected |
| Q3 | Exact computation reuse demonstrated on synthetic workloads; independent audit pending |
| Q4 | Real CPU inference acceleration demonstrated on Broadwell; follow-up optimisation and independent validation ongoing |
| Q5 | CPU-native low-rank adaptation and adapter recombination; research authorised, results pending |
| Q10 | System intelligence: formalise multistage tasks, check the formalisation, reuse checked formal capabilities instead of model calls; first results below |
| Q11 | Transfer of exact procedures from the PNP-001 corpus; first transfer (parity compensation) implemented and measured |
| Cross-cutting | Evolutionary mathematical optimisation and verified strategy reuse; research direction |

## Historical development status — 23 December 2026

M8 has been accepted with documented limitations. Earlier internal development reports record 3,201 passing RustedDuck library tests, 58 passing integration tests, 12 skipped library tests, 24 passing CrocMonster tests and 76 successful targeted process-termination recovery tests. Windows compilation checks passed; native Windows execution and power-loss safety have not been established.

Reported storage scaling from 12 to 16,392 versions retained approximately 54 KB of heap after opening, with a peak of 65 MiB and byte-exact verification of the latest state. The earlier storage growth test passed 4 GiB; the subsequent 100 GB storage acceptance run has now completed.

At 1 GiB, reported benchmarks against RustedDuck commit `8929452d` show 2.4× faster writing, 41% less opening time and 2.34× higher warm point-read latency. The point-read regression remains an open optimisation issue.

An integrated development test with 500,000 segments reported a 77.5 MiB process peak and at most 31 MiB of heap. Performance remains under investigation. A counting workload recorded 1.18 million page accesses across approximately 90,000 distinct pages. Import profiling attributed 52% of measured computation time to kernel page-management work and 20% to SHA-256. These findings identify investigation targets, not proven avoidable costs.

These are reported internal results, not independently reproduced benchmarks. The 100 GB storage capacity test is complete, but integrated operation at that capacity and end-to-end CPU-only AI performance have not been demonstrated. Cleanup is complete. See the latest Q1/Q2 update below.

## M8 research findings — 23 December 2026, 01:11 CET

Early experiments demonstrate three distinct optimisation mechanisms: replacing repeated computation with maintained knowledge, reducing redundant data access, and sharing common computational paths.

### Measured results

The comparison used 500,000 segments under an 80 MiB process limit without swap, with the concurrent 100 GB storage acceptance run paused during measurement.

| Operation | Previous | Updated | Observed improvement |
| --- | ---: | ---: | --- |
| Segment count | 107.7 s | 3.1 ms | Approximately 34,742× faster; updated timing is a single run |
| Search, mean latency | 117–126 ms | 65–78 ms | Lower latency; target below 60 ms not reached |
| Read requests per search | ~840 | ~290 | Approximately 65.5% fewer requests |
| Source retrieval | 9.5 s | 2.6 s | Approximately 3.65× faster; updated timing is a single run |

The count now uses transactionally maintained directory metadata instead of repeatedly traversing the dataset. Its read-side improvement must be evaluated alongside the cost of maintaining that metadata during updates.

Search results remained exact. A development-only batching overflow that returned 4,937 instead of 10,000 sources was corrected and covered by a dedicated regression test. All 10,000 sources were subsequently retrieved. The development report records 31 passing tests before the latest import changes; the full post-change suite remains pending.

### Access-pattern analysis

The original counting path recorded approximately 1.18 million page accesses across 90,000 distinct pages, or about 13.1 accesses per distinct page. These are reported page accesses, not necessarily distinct physical disk operations or kernel calls.

Import profiling identified repeated traversal and reconstruction of shared tree paths. Approximately 59% of measured computation time was attributed to the RustedDuck commit path. This attribution overlaps with the previously reported kernel and checksum costs and must not be added to them.

### Shared-path computation avoidance

For a batch of keys with tree paths P₁, …, Pₖ, the repeated path-visit model is:

- W_old = Σᵢ |Pᵢ|
- W_shared = |⋃ᵢ Pᵢ|
- Potential redundant visits = W_old − W_shared

The shared-path expression represents an idealised model for compatible updates on a common tree structure, not a general runtime bound. Actual costs include ordering, conflict detection, node reconstruction, persistence, verification and memory management.

At the time of this experiment, the existing insertion implementation was being adapted to process batches in storage-route order and reconstruct shared parent nodes once per batch, while preserving content ordering and transactional semantics. No new index or storage engine is introduced.

The preregistered import prediction is below 75 seconds compared with approximately 136 seconds for 500,000 segments; above 100 seconds is the stated falsification threshold. At that reporting point, the implementation had passed type checking. The prediction is retained as historical evidence. Outcome: the predicted change alone took 102–108 seconds, so the prediction was falsified. Together with later changes, the final version averaged 74.6 seconds over four runs.

### Relevance to CPU-only AI

These experiments illustrate the project's central strategy: improve effective computational capacity by reducing necessary execution work rather than relying on additional hardware. Their transfer to neural inference and token processing remains a future research objective, not an established AI performance result.

The 100 GB run is a storage acceptance test, not proof of integrated AI scalability. The subsequent acceptance decision is recorded below.

## M8 final acceptance — 23 December 2026

**Status: closed and accepted with documented limitations.** The research registry records M8 as `EVIDENZ` (supported by empirical evidence, not mathematically proved). The owner's acceptance and its limitations are recorded in the registry entry.

| Acceptance item | Reported outcome |
| --- | --- |
| RustedDuck storage capacity | 100 GB (approximately 93 GiB) completed |
| Peak memory during storage filling | 58 MiB |
| Integrated CrocMonster workload | 5 million segments, 8.3 GB |
| Latest storage version | Key-by-key checksum-based content verification |
| Historical storage versions | File-level checksum verification only |
| Integrated CrocMonster at 100 GB | Not verified |
| End-to-end CPU-only neural inference | Not yet demonstrated |
| Resource cleanup | Completed; 99.7 GB of disk space recovered |
| Q1 | Authorised; started after the RustedDuck integration |

The originally planned direct byte comparison of the entire 100 GB dataset was replaced by an authorised checksum-based verification procedure. Matching SHA-256 checksums provide cryptographic integrity evidence, not unconditional mathematical proof of byte equality. Historical versions were not individually verified key by key. Acceptance is a project decision with these explicit limitations, not a claim that every original test was completed unchanged.

For the 500,000-segment store containing 10,000 documents, complete document verification was performed with an earlier intermediate implementation; the final implementation verified 2,000 documents in that store. The final implementation verified all documents in the reported 5,000-, 50,000- and two 250,000-segment tests.

### Scaling and practical performance

Reported import measurements show approximately one read request per new segment at 500,000 segments and eight to nine at five million segments. Under concurrent load the storage device reached approximately 10,000 accesses per second. Randomly distributed tree pages are a plausible explanation, not an established cause. Larger batches and alternative storage layouts remain untested possibilities; neither is an established requirement.

The 80 MiB memory contract is a bounded-memory acceptance condition, not the sole optimisation objective. Practical execution time, total computational work, memory consumption and data movement must be evaluated together. Repeated multi-hour acceptance runs require a specific unresolved technical requirement and explicit approval.

### Cleanup and next milestone

The owner authorised deletion of the experimental dataset at `/root/m8-measure/g` after preservation of measurement records, verification evidence and implementation references. Unnecessary experimental artifacts must be removed and remaining processes released. Unrelated data must not be deleted. Cleanup was completed on 23 December 2026: the dataset was deleted after the evidence had been preserved, and 99.7 GB of disk space were recovered. Reported system RAM usage changed from 14.0 to 13.9 GB; this fluctuation was attributed to other services, not to the cleanup. No RAM saving is claimed from this operation.

At M8 closure, Q1 was in progress and no M8 experimental jobs remained running according to the final internal report. See the subsequent Q1/Q2 update below. No additional M8 experiments are authorised.

## Historical Q1 and Q2 research update — 23 December 2026

Q1 is provisionally frozen pending independent acceptance. The reported single-vector experiments on ten synthetic exactly low-rank GF(2) matrices achieved 3.6–84× product speedups, with retrospective amortisation thresholds of 86–1,246 products. These are host- and workload-specific measurements. Noisy matrices achieved at most 10% improvement in the initial experiments; random matrices yielded no useful decomposition. The prediction criterion (80% within 20% relative error) was reported as met in three later runs (salts 16–18), but independent verification and validation under different load remain outstanding. The mechanism behind H69 is unconfirmed; a controlled comparison with and without synchronisation remains outstanding.

Q2 is reported complete (CrocMonster commit `4fe5fc5`); Q3 has not started. The permanent reuse-first protocol includes read-only searches of PNP-001 and YM-001 for transferable mathematical properties, subject to existing access restrictions.

### Q2 — D4 residency and remapping (Stage 7)

The original page-accounting proposal was falsified before implementation: measured RSS increased by 64 KiB per touched block rather than 4 KiB per page. The alternative implementation extended the existing `Region`/`Residency` mechanism to remap only the lent range, without introducing a cache or storage subsystem. All 291 targeted version tests passed, including residency budgets, recovery, transactions and snapshots.

| Metric (64 MiB budget) | Previous | Experimental |
| --- | ---: | ---: |
| Median read latency | 17.2 µs | 17.1 µs |
| System CPU time | 2.87 s | 2.85 s |
| Remapping time (strace) | 1.76 s | 1.62 s |

The preregistered targets of at most 11 µs read latency and 30% less system CPU time were falsified. Release frequency, memory and the release-free 512 MiB read path were reported unchanged. Kernel profiling implicated fault-around mapping of 16 pages per random 4 KiB read and subsequent unmapping; this is a reported host-specific diagnosis, not a universal mmap limitation.

The experimental patch was reverted and preserved in the private ledger (`ledger/q2_stage7_d4_lent_mark.patch`). No D4 change was pushed to RustedDuck; the dependency remains at `169d4599`. Point reads using pread into existing `Payload::Owned` remain an unimplemented candidate; page-cache reading was reported at 1.8 µs, not an end-to-end replacement benchmark.

### Q2 — hardware and adaptive execution (Stages 8–10)

| Experiment | Reported result | Assessment |
| --- | --- | --- |
| GF(2) block transpose | 0.27–0.47 vs 6.1–9.5 ns per step; 16–23× speedup | Prediction confirmed; outputs identical by assertion |
| Sequential bandwidth | 9.6 GB/s | Confirmed |
| Page versus line access | 2.6–2.8× | Predicted ≥3× falsified; THP inactive |
| Shared versus separate cache lines, eight threads | 10.1–10.9× slower with sharing | Confirmed |
| Adaptive selection | No switches in three runs; forced k=1 switched to k=8 with 36–44% gain | Positive control passed |
| Hardware profile | 33 entries; validation reported VALID | Recorded |

Separate cache lines under eight threads cost 16–19 ns per operation versus 8.9 ns with one thread; the cause remains unresolved. Adaptive selection uses a reported 15% improvement threshold. The contiguous M4RM layout (k=4–8), block transpose and switching threshold are candidates for subsequent integration, not evidence of end-to-end neural inference acceleration.

The internal transpose reuse audit found only element-wise or bitwise implementations. Detailed Q2 evidence is reported in the private ledger (`ledger/q2_audit.md`, Stages 7–10). Results are internal host-specific measurements, not independently reproduced benchmarks.

Direct CPU and system energy measurements are unavailable on the current virtual host. CPU-time-based energy ratios may be reported only as conditional estimates under equal average CPU power; they are not measurements of total system energy.

## Current research status — 24 December 2026

The first end-to-end CPU inference acceleration has been reported on the Contabo Broadwell virtual host. The following results are internal research evidence, not independent reproduction or general performance guarantees.

### Q3 — Exact computation reuse

CrocIR classifies constant, linear, affine and general bitwise computations and reconstructs algebraic normal forms using the GF(2) Möbius transform. Synthetic experiments reported exact reconstruction and persistent reuse across processes, with 31 passing unit tests at that stage. Absolute cost-model predictions were falsified; the representation-selection rule performed substantially better. Large synthetic speedups do not establish equivalent gains in neural inference. Independent mathematical and implementation audits remain pending.

### Q4 — Reference Workload 01

BitNet b1.58 2B4T, batch-one generation, 2,048 prompt tokens and 256 generated tokens, compared against the pinned optimised bitnet.cpp baseline.

| Metric | Reported outcome |
| --- | --- |
| Stock request latency | 82.2 s |
| Request with dw ternary GEMM kernel | Approximately 65 s (1.26× faster) |
| Prefill speedup | 1.32–1.89× |
| CPU time per complete request | 22% lower |
| Additional memory for dw | 14 MB |
| Kernel preparation | None |
| Correctness | Tested final prompt logits bit-identical; 256/256 generated tokens identical |
| CrocMonster regression tests | 42/42 passed |

The kernel combines established techniques including delayed integer accumulation, lookup-based weight unpacking and aligned accesses. Overflow bounds and implementation correspondence remain subject to independent audit. The public research examples were reported committed as `db20fbb`; the integrated upstream experiment is not claimed to be a public production integration.

The 50% resource-reduction objective has not been reached. Energy is not directly measured on this host. Wall-clock time, CPU time, memory and energy must be evaluated separately.

### Negative results and follow-up research

- Certified LM-head screening preserved tested greedy tokens but did not improve integrated decode latency. Passive OpenMP waiting did not resolve the overhead. Persistent screen loading was slower than reconstruction; reconstruction is preferred for this workload.
- Under controlled competing CPU load, eight threads achieved only 0.37× the throughput of four threads and consumed approximately three times the CPU time. This is host- and condition-specific evidence, not a universal thread-selection rule. Existing OpenMP mechanisms must be evaluated before implementing a new adaptive selector.
- RegLUT already implements exact ternary lookup computation relevant to G1. The interleaved single-thread comparison reported near parity with dw (dw/RegLUT ratio approximately 0.97), rather than the predicted advantage. No additional lookup kernel is justified by this result on Broadwell.
- Batched speculative verification (G2) produced 0/32 bit-identical logit rows, with maximum observed difference approximately 0.653. All 32 tested argmax decisions agreed, but this does not guarantee future agreement. The batch-one positive control matched exactly. The tested verification path is not accepted as exact; attention and the F16 output head require further analysis. The ternary integer matmul path has a separate conditional batch-invariance argument.
- Combining conservative decision bounds with selective sequential verification is an untested research hypothesis, not a demonstrated improvement.
- Synchronisation, low-thread-count execution and context reuse remain under investigation. Repeated-context workloads must be reported separately from the unchanged cold-context reference.
- Independent Kaggle CPU validation was reported in progress; no result is asserted here. Oracle validation and independent audits remain outstanding. No GPU quota is authorised for these experiments.

The current latency decomposition is approximately 40 s prefill plus 25 s decode. For additional speedup factors s_p and s_d, the idealised combined latency is 40/s_p + 25/s_d seconds, before integration overhead. A 50% wall-clock reduction against stock requires at most 41.1 s. This is a cost model, not a benchmark.

### Q5 — CPU-native adaptation

Research is authorised into LoRA, quantised and ternary model adaptation, adaptive rank selection, shared adapter bases, residual compensation and mathematically controlled adapter recombination. Existing implementations and primary literature must be audited before new implementation. Parameter-count reductions are not equivalent to reductions in total training cost. No Q5 performance or training-quality result is claimed.

### Evolutionary mathematical engineering

The proposed cross-cutting research direction extends the existing architecture using established mathematical mechanisms from graph-based genetic programming (TPOT/TPOT2), equality saturation (egg), tensor graph superoptimisation (TASO/Tensat), relational and linear algebra optimisation (SPORES), and instruction-level optimisation (STOKE/LLVM).

The objective is to discover, compose and verify transformations across mathematical expressions, algorithms, representations, persistent storage, memory and processor execution. Exact transformations require verified semantic equivalence; approximate transformations require explicit error and quality criteria. Search, verification and persistence costs must be included in amortisation decisions. SHAP may help prioritise candidates but is not a correctness proof.

Reuse existing Rust implementations and CrocMonster capabilities rather than creating duplicate optimisation engines. The integrated evolutionary search loop, cross-level automatic discovery and neural knowledge extraction remain research objectives, not implemented capabilities. No scientific novelty is claimed for the established constituent methods.

### Q10 — Formalise, check, reuse (24 December 2026)

The local reference model (Qwen3.6-35B-A3B, IQ3_XXS, CPU only) writes a short formal program for a task; CrocMonster evaluates it exactly (`src/calc.rs`, `src/formal.rs`: rational arithmetic, named stages, counting over Boolean constraints). Unused stages are removed before execution. A coverage check requires every number of the task text to be used. Two independently prompted formalisations must agree, and their agreement at 8 fixed pseudo-random points is required (evidence that they are the same computation, not a proof). An accepted formalisation becomes a template stored as a capability. Later tasks with the same structure are then answered without a model call.

One run per prompt; evidence, not a general claim:

| Set | Direct model answer | Via formal program |
|---|---|---|
| Q10-1 arithmetic (10) | 6/10 | 10/10 |
| Q10-1 logic (10) | 2/10 | 10/10 |
| Q10-2 multistage word problems (24, six families) | 0/24 | 20/24 |

- **Dual check on Q10-2:** 16 answers accepted, 0 of them wrong.
- **Capability reuse:** 20/24 correct with 20 model calls instead of 48, 0 errors.
- **Limitation:** all four failures were grammar failures in one family; the parser now accepts the model's Boolean syntax.

Q10-3 (confusable wording) and Q10-4 (distractor numbers, inverse percentages, percentage points, minutes, compound interest, inclusive ranges), 24 tasks each, one run per prompt:

| Set | Direct model answer | Formal program (F1) | Accepted by the dual check and correct | Accepted but wrong | Model calls with reuse |
|---|---|---|---|---|---|
| Q10-3 | 1/24 | 23/24 | 19/24 | 0 | 16 instead of 48 |
| Q10-4 | 12/24 | 24/24 | 23/24 | 0 | 14 instead of 48 |
| Q10-5 longer multistage tasks | 7/24 | 24/24 | 24/24 | 0 | 12 instead of 48 |

- Q10-3 and Q10-4 acceptance figures are rescorings with the current acceptance rule. Percentages written as rates or factors (0.3, 1.1) count as uses of the text number. Coverage counts only statements the answer depends on.
- A task with irrelevant numbers is accepted when both formalisations independently leave exactly the same numbers unused.
- The traps did not produce a well-formed but wrong formalisation at this model, so the protective value of the dual check is still unmeasured.
- **Less neural work per formalisation (Q10-6):** a persistent local model server keeps the shared instruction block in its KV cache, so only about 60 instead of about 230 prompt tokens are evaluated per call. This halves the median formalisation call from 37 s to 18 s on the same CPU with the same model, and accuracy is unchanged (24/24). The CLI uses it with `CROC_SERVER=host:port`.
- **Within 8 GB of RAM (Q9-3):** the 13 GB reference model runs unchanged inside an 8 GB memory cgroup at about 3.4 tokens/s for generation, about 0.56× the unconstrained speed. The limit was verifiably active, and there was no out-of-memory kill. The experts a token routes to are local enough that the page cache serves most of them.
- **What the network computes when it answers directly (Q12-X):** 24 instances per family and an exact enumeration of candidate expressions. Apart from the cases it gets right, the direct answers follow no consistent function of the inputs. The one systematic error found: in one family the discount is ignored in 15 of 24 answers. Formalisation remains the usable path.
- **Smaller formaliser (Q10-8):** with Qwen3-4B as formaliser, 16/24 answers are accepted and correct and none is accepted wrong, at half the time per new task structure. Four well-formed but wrong programs (one name used for two quantities) were all rejected by the dual check.

The answer path is a library function (`src/pipeline.rs`, CLI `examples/croc.rs`): stored capability first, otherwise two checked formalisations, then the confirmed template is stored. Example: after the Q10-2 run, a new coat-price task with unseen numbers was answered from the stored capability in about 1 ms without a model call. Through the model it takes about 100 s. A Q10-3 set with deliberately confusable wording measures whether the second formalisation catches misreadings.

### Q11 — Exact procedures from the PNP-001 corpus

`src/select.rs` chooses the exact procedure from the structure of a Boolean constraint instance before execution:
- closure classes: constant, affine (Gaussian elimination), bijunctive (2-SAT), Horn and dual-Horn;
- then matching routes for one-in-three structure; pairwise at-most-one constraints written as one-in-three with a private slack variable are first merged into one exact-one constraint per clique (same solutions on all other variables), so that the matching route applies;
- then a short budgeted search (DPLL with unit propagation, 2000 nodes) for instances without an XOR part;
- then parity compensation;
- if compensation gives up on an instance with an XOR part, the same budgeted search;
- then the general factor kernel.

Every witness is checked.

`src/compensate.rs` transfers proved results of the earlier constraint research:
- **Parity space minus defects:** the solution set is the parity space minus affine defects.
- **Exact defect elimination:** locally empty, full or affine constraints are absorbed into the parity space.
- **Primal/dual contraction:** the remainder is counted on the smaller of image and kernel.
- **Affine branching:** used where the contraction would be too large. It decides with a witness in polynomial space.
- **Phase cancellation:** combinations of two-variable defects whose quadratic parts cancel yield affine equations valid on every solution. This passes the barrier of purely affine local rules.
- **Matching routes for one-in-three instances:** occurrence at most two is decided by a maximum matching; occurrence three is decided through a small parity quotient over the variables that occur three times, then a matching.
- **Dual syndrome decision:** a small residual dual space is decided by reachable syndrome sets, with a witness lift.
- **Hybrid contraction fallback:** where the adaptive contraction exceeds its budget, phase sums, Möbius inversion and recursive separators are tried before branching. Each attempt gets a quarter of the budget, and the fallback is abandoned after two failures in one count.
- **Core reduction:** available, but opt-in. Measured, it was slower overall on the parity families.

The implementation agrees with brute force on 4000 random counts and 2000 random decisions. On 90 generated instances (n ≤ 120) it agrees with the kernel, the selector and a DPLL baseline on every instance.

Measured effect (medians, one host, one run per instance):
- **Parity-structured families:** select time fell about 95× (Tseitin plus one-in-three constraints) and about 8× (random one-in-three) against the previous kernel route.
- **Tseitin UNSAT:** decided in about 40 µs, where the DPLL baseline times out after 30 s.
- **Pure clause instances:** compensation is slower than the kernel, so it is used only when a parity part exists.
- **Exact-one encodings of random 3-SAT (density 6):** all 12 instances decided, 7 of them UNSAT. Bounded-degree reasoning provably needs linear degree on this family, so small branching remains necessary.
- **The same family plus XOR constraints (n = 12–20):** compensation gives up, and the kernel took up to 17.6 s (median 12.8 s at n = 20). The search fallback decides every instance in at most 15 ms. Routes on the other parity families are unchanged.
- **Pigeonhole PHP(n+1, n), pair encoding:** each pigeon pair and hole is one one-in-three constraint with a private slack variable, so every variable occurs n+1 times and no matching route applies. Without the clique merge, the search exceeded its budget from n = 7 on and compensation took 3.5 s (n = 7) and 49.7 s (n = 8). With the merge the matching route answers UNSAT in under 1 ms up to n = 8 and in 8 ms at n = 12; plain DPLL times out after 60 s from n = 10.
- **Search before compensation without an XOR part:** select is about 15× faster on the 3-SAT family and about 3× faster on random one-in-three. On the 3-SAT family compensation gives up from 10 variables on, while the search decides every instance up to 60 variables in under 1 s. With an XOR part, compensation stays first.
- **Hybrid fallback with its cost guard:** the count tail on random one-in-three instances is 7–10× smaller than with the unguarded fallback. Counts on the 3-SAT family keep a 3.5× gain over branching alone. Counts are identical in all arms.

## E1 — own inference engine for Qwen3.6-35B-A3B (status 28 December 2026)

A Rust-only engine (`runtime/src/engine.rs`, examples `eng`, `kld`, `qa`, `wq`) runs Qwen3.6-35B-A3B on 4 CPU cores and 8 GB RAM without llama.cpp.
Every hypothesis was preregistered with a threshold before measurement. Full report (German): [reports/E1-ENGINE-REPORT-2026-12-28.md](reports/E1-ENGINE-REPORT-2026-12-28.md).

Architecture and weight-provenance audit, hardware derivation of the 10/20 tok/s targets, and E1-53 (verified capabilities in the chat server): [reports/E1-AUDIT-2026-12-28.md](reports/E1-AUDIT-2026-12-28.md).
Summary:
- E1 links no llama.cpp code. It depends on GGUF and the ggml block formats.
- Only the experts were re-derived from the original BF16; all dense weights are still the unsloth Q8_0.
- 10 tok/s is the DRAM floor of the current representation: 2.4 GB/token at 24 GB/s.
- A task class that has been verified once is answered exactly in about 1 ms instead of about 190 s.

Best point so far: **GQ3T with channel selection at 50 % (`ENG_CH=0.5`)**.

| | Original UD-IQ4_XS | GQ3R (previous start) | **GQ3T + CH 0.5** |
|---|---|---|---|
| File size | 17.73 GB | 17.73 GB | **17.73 GB** |
| KL divergence to Q8_0 teacher (1024 tokens) | 0.0255 | 0.0214 | **0.0246** |
| Hard questions without thinking | 25/30 | 27/30 | **27/30** |
| Decode seconds per token (own engine, n=2, loaded host) | – | 0.68 | **0.49 (−28 %)** |
| Down-projection rows read per token | 100 % | 100 % | **≈ 50 %** |

How the gains were made:
- **Cleaner weights.** Experts were requantized from the BF16 originals with GPTQ and a real Hessian. At the same size, KL divergence fell by 20 % and hard questions rose from 25/30 to 27/30.
- **Thinking with a budget and an early exit.** On the same 30 hard questions this reaches 30/30, with a mean answer length of 146 tokens.
- **Less neural computation per token.** Only the half of the expert channels with the largest contribution feeds the down projection. The down weights are stored channel-major (`wq tdown`), so the skipped rows are never read. An AVX2 kernel does this and is bitwise equal to its scalar version.

Measured but not adopted:
- Fewer experts per token (k=6/4).
- Cheaper channel scores.
- Rounding the dense 8.5-bit weights to 4.25 bit, both plainly and with GPTQ. GPTQ cut the per-matrix error 4–13×, but model-level fidelity still missed the bar.
- Speculative decoding.

Next steps:
1. Sequential GPTQ calibration for the dense weights.
2. A gate/up channel pre-screen.
3. Thinking mode on GQ3T + CH 0.5.
4. A clean speed comparison against llama.cpp.
5. Integration into `crocsrv`.

## Documentation

- [E1 engine report 2026-12-28](reports/E1-ENGINE-REPORT-2026-12-28.md)
- [E1 audit 2026-12-28](reports/E1-AUDIT-2026-12-28.md)
- [CPU-only validation 2026-12-29](reports/CPU-VALIDATION-2026-12-29.md): quality, latency, CPU, memory, energy indicator; own engine vs llama.cpp with and without CrocMonster kernels (German)
- [Final system validation 2027-01-01](reports/FINAL-SYSTEM-VALIDATION-2027-01-01.md): RustedDuck vs DuckDB, model-only reference vs complete system (first-time and repeated), E1-A2 closure, goals met and not met (German)
- [Architecture](ARCHITECTURE.md)
- [Development principles](DEVELOPMENT.md)
- [Memory research](CROCMEMORY.md)
- [Adaptive selection](CROCSELECT.md)
- [Neural research](CROCNEURAL.md)
- [Evolution and optimisation](CROCEVOLUTION.md)
- [Spatial indexing](CROCATLAS.md)
- [Graph research](CROCGRAPH.md)

## Scientific scope

The project investigates avoidable computational work and underutilised efficiency in software and hardware interaction. It does not claim that bounded-memory storage, algebraic factorisation or adaptive optimisation are individually novel. The proposed integrated approach requires reproducible experiments, comparison with strong existing systems and a systematic literature review before any claim of scientific novelty or general superiority can be established.

CrocMonster is an active research project, not a production-ready AI platform.
