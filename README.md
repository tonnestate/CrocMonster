# CrocMonster

**Mathematics First. Assembly Last. Hardware Limits as Reference.**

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
| M8 | Bounded-memory persistent storage and integration |
| Q1 | Verified algebraic computation avoidance over GF(2), including amortisation and negative controls |
| Q2 | Adaptive memory and hardware hierarchy optimisation |
| Q3 | Reuse of established knowledge in place of repeated computation |
| Q4 | Validation on a real neural inference workload |

## Development status — 23 December 2026

M8 remains open. Internal development reports record 3,201 passing RustedDuck library tests, 58 passing integration tests, 12 skipped library tests, 24 passing CrocMonster tests and 76 successful targeted process-termination recovery tests. Windows compilation checks passed; native Windows execution and power-loss safety have not been established.

Reported storage scaling from 12 to 16,392 versions retained approximately 54 KB of heap after opening, with a peak of 65 MiB and byte-exact verification of the latest state. The storage growth test passed 4 GiB; the 100 GB acceptance run remains incomplete.

At 1 GiB, reported benchmarks against RustedDuck commit `8929452d` show 2.4× faster writing, 41% less opening time and 2.34× higher warm point-read latency. The point-read regression remains an open optimisation issue.

An integrated development test with 500,000 segments reported a 77.5 MiB process peak and at most 31 MiB of heap. Performance remains under investigation. A counting workload recorded 1.18 million page accesses across approximately 90,000 distinct pages. Import profiling attributed 52% of measured computation time to kernel page-management work and 20% to SHA-256. These findings identify investigation targets, not proven avoidable costs.

These are reported internal results, not independently reproduced benchmarks. Full integrated memory acceptance, the 100 GB deployment target and end-to-end CPU-only AI performance have not yet been demonstrated. Q1–Q4 must not begin before M8 acceptance and remain subsequent research assignments.

## Documentation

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
