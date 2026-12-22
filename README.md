# CrocMonster

**Mathematics First. Assembly Last. Hardware Limits as Reference.**

CrocMonster is a CPU-native research project for verified adaptive computation. Its objective is not merely to accelerate existing computations, but to identify which computations can be avoided, transformed, reconstructed or replaced by previously validated knowledge.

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
- No mandatory GPU or cloud dependency.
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

## Development status — 22 December 2026

M8 remains open. Internal development reports record 3,201 passing RustedDuck library tests, 12 skipped tests and 76 successful targeted process-termination recovery tests on the latest reported tested storage implementation. These tests do not establish power-loss safety.

Reported 256 MiB benchmarks against RustedDuck commit `8929452d` show improved writing and opening performance, with a 1.51× warm point-read latency regression. Full-scale storage acceptance, version scaling, integration and platform validation remain outstanding.

These are reported internal results, not independently reproduced benchmarks. The 100 GB deployment target and complete end-to-end memory contract have not yet been demonstrated. Q1–Q4 are subsequent research assignments, not completed capabilities.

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
