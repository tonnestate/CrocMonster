# CrocMonster — Development Governance

**Version 1.0** — Normative companion to ARCHITECTURE.md

## 1. Single Implementation Architecture (SIA)

Every mathematical capability has one authoritative semantic contract, one accountable owner and one canonical public interface. Multiple hardware backends and independent reference implementations are permitted behind that contract. Architectural component names do not automatically imply separate crates, services or implementations.

Reuse existing FruitStack capabilities before creating new code. No additional database is required. Rust is the implementation language; native assembly is reserved for validated execution kernels.

## 2. Global Capability Registry

Maintain a version-controlled, machine-readable registry in the repository, without introducing a database. Each entry records:

- Stable capability ID, mathematical semantics, domain, preconditions, exactness and error contract.
- Canonical owner, repository, source path, revision, public interface and license.
- Supported backends, target features, reference implementation and verification evidence.
- Consumers, dependencies, resource bounds, benchmark provenance and lifecycle status.

Example capability ID: algebra.gf2.rank. Its actual owner must be determined by source audit. Proposed registry entries are not evidence of existing implementations.

## 3. Mandatory reuse-first gate

Before writing or extending a capability:

1. Search the registry, relevant repository sources, research ledgers, notes, Lean statements and existing tests.
2. Compare semantic contracts, not merely names. Record search scope, candidate paths and revisions.
3. Reuse an existing compatible implementation. If insufficient, extend its canonical owner rather than copying it.
4. If no compatible implementation exists, reserve a unique capability ID and assign an owner before coding.
5. Record the decision, rejected candidates and reasons. Missing repository access blocks claims that the audit is complete.

Apply the existing reuse-first skill where available. Do not silently substitute a new workflow for it.

## 4. Provisional ownership map

| Capability | Proposed canonical responsibility |
|---|---|
| Binary operations | CrocALU |
| Rank and algebraic reduction | Shared algebraic kernel |
| Tensor contraction | Shared tensor kernel |
| Streaming | CrocStream |
| Resource bounds | CrocBounds |
| Scheduling | CrocScheduler |
| Persistence | RustedDuck |
| Native code generation | CrocCompile, including CrocJIT |
| Model consolidation | CrocSoup |

These assignments are provisional until existing sources are audited. QICE, PNP, CrocPhysics, CrocQuantum and CrocCUDA consume shared capabilities rather than owning duplicate implementations.

## 5. Semantic deduplication

Use progressively stronger comparisons: exact hashes, normalized syntax, control/data-flow graphs, typed algebraic canonicalization, truth tables, ANF/AIG and bounded equivalence checking. Use Lean or translation validation where applicable. For Boolean a,b, a+b-2ab over integers equals a XOR b; this identity is not valid for arbitrary integer inputs.

Distinguish exact equivalence from sampled agreement and approximate similarity. General program equivalence is undecidable; unsupported cases require review, not automatic merging. Preserve arithmetic width, overflow, floating-point semantics, effects, aliasing and domain assumptions.

## 6. Duplicate implementation gate

Before accepting a change, require a registered capability ID for each new public mathematical operation, an ownership decision and reuse evidence. Local validation tooling should detect duplicate IDs, conflicting owners, missing evidence and suspicious structural matches. Semantic candidates require review. Do not claim that a passing scan proves absence of all duplicates.

Keep the gate local and explicit; do not introduce CI without authorization. The gate is a required development policy; enforcement tooling is not yet implemented.

## 7. Horizontal architecture

Application and research components consume shared mathematical contracts through the registry. Common algebra, tensor, projection, rank and transformation kernels lower through CrocALU/CrocCompile. CrocHAL selects supported hardware backends; RustedDuck supplies persistence. Do not create a private algebra library for each component.

Reference implementations, SIMD specializations, test oracles and independently verified implementations are intentional exceptions when documented. They must not become competing public APIs.

## 8. Consolidation protocol

When duplicates are found, inventory callers and semantic differences, select the canonical owner, migrate consumers, verify behavior and performance, then remove redundant production paths. Preserve provenance and necessary reference tests. Do not delete code merely because names or sampled outputs match. Use staged changes and rollback points.

## 9. Agent work orders

Every implementation task must identify the capability, registry entry, owner, source audit, intended files, acceptance tests and resource contract. Report reuse decisions and unresolved access or equivalence questions. Do not reopen established research results without evidence. Do not invent missing implementations or verification status.

## 10. Acceptance and limitations

Measure duplicate public contracts, unregistered capabilities, conflicting owners, reuse rate and consolidation regressions. Track audit coverage explicitly. Zero duplicate registry IDs is a structural target, not proof of semantic uniqueness.

This document defines mandatory governance, not implemented enforcement. The registry inventory, actual ownership map and local gate tooling remain to be established. ARCHITECTURE.md remains the research specification; this document governs implementation decisions across its components.
