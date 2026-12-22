# CrocTune — CPU-Native Adaptive Training & Soup Integration

**Version 1.0** — Companion to ARCHITECTURE.md v1.2, DEVELOPMENT.md and CROCEXTRACT.md.

## 1. Objective
Preserve effective post-training and continual adaptation while migrating BitNet b1.58 2B4T to native Rust and assembly. No mandatory GPU, cloud or Python runtime in the target system. Existing Python implementations may serve as offline references. CPU training practicality must be demonstrated, not assumed.

## 2. Soup reuse inventory
Upstream: https://github.com/MakazhanAlpamys/Soup (Apache-2.0). The README reviewed on 2026-12-22 describes v0.78.0, layer streaming, PEFT, quantization-aware training, gradient checkpointing, activation offloading, distillation, adapter merging, knowledge editing, retention evaluation, feedback-driven continual learning, canary deployment and rollback. CPU training is experimental and documented as disabling quantization. Its GPU benchmarks do not establish CPU performance or BitNet compatibility.

Audit exact source revisions, licenses, dependencies and tests before extraction. Reuse algorithms, configuration semantics and validation protocols rather than importing a second training runtime. Soup CLI and the Model Soups research method are distinct.

## 3. Canonical responsibilities
CrocTune owns weight adaptation and optimizer contracts; CrocLearn owns continual-learning policy; CrocSoup owns compatible adapter consolidation; CrocStream owns streaming and offloading; CrocCache owns working-set caching; CrocALU owns numerical kernels; CrocCompile owns lowering and quantization execution plans; CrocExtract owns reference-model migration; CrocScheduler owns scheduling; CrocBounds owns resource contracts; PhysalisMe searches admissible strategies; RustedDuck owns persistent state and transactional versioning. Audit existing implementations under DEVELOPMENT.md before creating code. These are responsibilities, not independent training engines.

## 4. Dual weight architecture
Maintain a canonical trainable checkpoint (BF16 and/or FP32 according to the numerical contract), versioned adapters, optimizer state when needed, and derived packed ternary inference weights. Quantization is generally irreversible: packed weights cannot recover the original master checkpoint. Maintain stable tensor identifiers, shapes, layouts, scales, quantization rules and provenance across representations.

Native code must load mutable weights through typed buffers rather than embedding all weights as immutable instructions. Specializations dependent on weight values require explicit dependency tracking and invalidation. Publish coherent model snapshots atomically; invalidate affected packed blocks, compiled plans and KV caches as required. Preserve rollback and reference execution.

For 2.4 billion parameters, idealized uniform storage is 9.6 GB FP32, 4.8 GB BF16, 2.4 GB INT8, 0.6 GB at two bits, or approximately 0.476 GB at log2(3) bits. These are arithmetic illustrations, not actual BitNet checkpoint sizes; nonternary parameters, scales, metadata, gradients, activations and optimizer states add costs. All required persistent deployment assets, including those needed for local adaptation, count toward the 100 GB decimal cap. Peak RAM is a separate constraint.

## 5. Parameter-efficient adaptation
Begin with frozen-base LoRA on selected compatible linear operators. For W of shape m by n, represent the update as BA with B of shape m by r and A of shape r by n, requiring r(m+n) trainable parameters plus any explicitly trained extras. For a 4096-square matrix and rank 16 this is 131072 parameters versus 16777216, a 128-fold parameter reduction, not a 128-fold training speedup.

Define scaling, initialization, target modules, gradient semantics and precision. Evaluate adapter rank and target selection per layer under CrocBounds; PhysalisMe may search candidates and QICE may provide justified factorization methods. Do not assume GF(2)/GF(3) rank equals real-valued LoRA rank. Retain adapters separately until merge and requantization pass regression tests.

QLoRA is a reference for frozen quantized-base adaptation, not proof that its NF4 kernels or quantization assumptions apply to native BitNet. Establish BitNet-specific forward and backward contracts, including straight-through estimators where appropriate. Distinguish exact derivatives from surrogate gradients.

## 6. Scientific inventory
- LoRA: https://arxiv.org/abs/2106.09685
- QLoRA: https://arxiv.org/abs/2305.14314
- GaLore: https://arxiv.org/abs/2403.03507
- ReLoRA: https://arxiv.org/abs/2307.05695
- MeZO: https://arxiv.org/abs/2305.17333
- Exact Layer Streaming: https://doi.org/10.5281/zenodo.21918325
- Model Soups: https://arxiv.org/abs/2203.05482

Audit primary literature and implementation compatibility before adoption. GaLore targets gradient-state compression; ReLoRA periodically merges low-rank updates; MeZO estimates directional derivatives from perturbed forward evaluations without conventional backpropagation activation storage. MeZO still incurs forward computation and may require many evaluations; perturb trainable continuous parameters, not arbitrary packed ternary bits. Compare convergence, quality, memory and wall-clock cost rather than assuming any method is superior.

## 7. CPU-native layer streaming
Adapt Soup's frozen-layer streaming principle to SSD/RAM/cache/register working sets. Use bounded buffers, tiled kernels, prefetch, activation checkpointing and recomputation where measured beneficial. Hardware caches are not directly controlled as general-purpose storage. Backward propagation requires the appropriate weights, activations or recomputed states and deterministic random-state handling. Model full forward/backward traffic, optimizer state and scheduling overhead. Avoid unnecessary weight decoding and nested thread pools.

Soup's README documents a repaired NF4 defect where forward results remained correct while gradients were wrong. Therefore validate forward and backward independently. Do not inherit published GPU throughput or memory claims as CPU results.

## 8. Training IR and numerical validation
Extend shared CrocIR with differentiable operator contracts, backward rules, saved-state requirements, quantization surrogates, mutation effects and precision. Reuse canonical kernels rather than create a separate algebra library. Compare reference forward outputs, loss, gradients, optimizer updates and multi-step convergence; use finite differences for differentiable reference functions and explicit tests for surrogate rules. Test streaming against resident execution, including tails, checkpoint resume, overflow and reproducibility. Exact equality and numerical tolerance are distinct.

## 9. Continual learning and deployment
Collect authorized feedback with provenance; construct versioned training and held-out evaluation datasets; check leakage; train a candidate adapter; assess target improvement, retention, safety and resource budgets; deploy a bounded canary; atomically promote or roll back. Never train directly on every unverified interaction. Maintain an immutable baseline and replay/evaluation sets. Explicit knowledge updates and executable capability learning need not modify neural weights.

## 10. CrocSoup consolidation
Merge only compatible adapters or checkpoints with matching base identity, tokenizer, architecture and tensor contracts. Weighted averaging, low-rank composition and ternary majority are distinct operations. XOR deltas are reversible storage encodings, not numerical gradient updates. Validate merged continuous weights before requantization, then validate the derived inference snapshot. Preserve originals until acceptance; enforce bounded checkpoint retention and storage budgets.

## 11. Implementation gates
1. Audit Soup, BitNet master checkpoint and existing internal capabilities.
2. Establish unchanged CPU inference and a trusted training reference.
3. Demonstrate one small adapter update with forward/backward parity and checkpoint resume.
4. Measure CPU-only LoRA on BitNet with explicit RAM, sequence length, batch size and hardware.
5. Compare resident versus streamed training and adaptive ranks.
6. Evaluate MeZO, GaLore, ReLoRA and quantization-aware adaptation only under justified contracts.
7. Validate adapter merging, requantization, native execution and rollback.
8. Demonstrate continual adaptation with held-out retention tests and deployment size enforcement.

Measure trainable parameters, peak RAM, persistent bytes, tokens per second, time to target quality, energy, gradient error, retention, compilation overhead and inference regression. Include SSE2 fallback and optional newer CPU backends. Report failures and adverse cases.

## 12. Status
This is a research and implementation specification, not an implemented training engine. Soup README and repository metadata were inspected; source-level audit, BitNet compatibility, scientific reference verification, CPU training performance and numerical equivalence remain open. No new database, duplicate compiler, model download, code or CI is introduced.
