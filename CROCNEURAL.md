# CrocNeural — Evolutionary Neural Extraction and Structure-Aware Training

**Version 1.0** — Companion to ARCHITECTURE.md v1.5, CROCEXTRACT.md, CROCTUNE.md, CROCEVOLUTION.md, CROCMEMORY.md, CROCSEQUENCE.md and DEVELOPMENT.md.

## 1. Objective and canonical ownership
Train neural representations to become amenable to algebraic compression, structured execution and validated replacement by executable capabilities. Treat extraction as an iterative learning process rather than one-time post-training compression. CrocNeural is a research specification coordinating CrocTune (weight adaptation), CrocExtract (replacement), PhysalisMe (evolution), CrocSHAP (attribution), CrocSoup (consolidation), CrocIR/CrocCompile (lowering) and RustedDuck (persistence). No duplicate training or extraction engine. CPU-only Rust/assembly execution and supported adaptation, SSE2 fallback and the 100 GB persistent deployment limit remain mandatory.

## 2. Structure-aware learning objective
Optimize a task loss plus explicitly defined structural penalties: L = L_task + lambda_rank*L_rank + lambda_sparse*L_sparse + lambda_structure*L_structure. Candidate penalties include low-rank surrogates, group sparsity, structured matrix parameterizations, spectral concentration and deviation from certified symmetries. Define domains, normalization and coefficients per layer and task. Rank and discrete structure are generally not differentiable; use justified surrogates, constrained parameterizations or bounded discrete search. Do not equate low rank over real numbers with rank over GF(2) or GF(3). Penalizing structure does not guarantee compressibility, accuracy or physical speedup.

## 3. Reuse-first mathematical inventory
Audit QICE matrix/tensor factorization and structured representations; PNP residual-state equivalence and dependency reduction; ACG shared substructures; CrocQuantum spectral transforms; YM symmetry and invariant-subspace techniques; PhysalisMe program synthesis; CrocSHAP interaction attribution; CrocSoup validated consolidation. Record source commits, exact hypotheses, licenses, tests and numerical domains. Transfer only applicable mathematical identities; no reliance on an unverified general P=NP result or Yang–Mills mass gap. Invariant subspaces of one operator need not be preserved by arbitrary neural nonlinearities.

## 4. Trainable structured representations
Investigate low-rank factors, block sparsity, structured sparse matrices, low displacement rank, Monarch-style factorizations, shared dictionaries, tensor factors and ternary parameterizations. Begin with layer-local experiments on frozen reference checkpoints. Compare direct structured parameterization against regularization followed by extraction. Preserve tensor shapes, scaling, quantization and numerical contracts. Maintain canonical master weights or authorized trainable adapters according to CROCTUNE.md; derived packed weights are versioned and invalidated on update. Do not assume arbitrary pretrained weights can be losslessly represented in a smaller format.

## 5. Recursive extraction and learning loop
1. Establish reference outputs, quality and hardware costs.
2. Use CrocSHAP and structural analysis to propose relevant interactions and candidate replaceable subgraphs.
3. Generate algebraic representations and typed executable alternatives using QICE, PNP, ACG and PhysalisMe.
4. Adapt eligible weights or adapters through CrocTune to improve compatibility with candidate structures.
5. Evaluate candidates in shadow mode using CrocExtract; prove exact replacements or measure approximate fidelity.
6. Lower accepted operators through CrocIR/CrocCompile to shared Rust/assembly kernels.
7. Consolidate compatible changes through CrocSoup, retain rollback snapshots and persist provenance in RustedDuck.
8. Repeat within explicit iteration, time, RAM and storage budgets; stop when marginal gains fail acceptance criteria.
No attribution score alone authorizes deletion, no unrestricted generated code, no automatic promotion from training data.

## 6. Four-stage extraction contract
Stage 1: unstructured weights to trainable structured weights.
Stage 2: structured weights to compact matrix/tensor representations.
Stage 3: compact representations to typed mathematical operators.
Stage 4: operators to native CPU kernels.
Each stage has independent correctness, quality, cost and rollback gates. A structured matrix is not automatically a symbolic algorithm; a kernel is an implementation, not evidence of semantic equivalence. Allow partial extraction and reference fallback. Exact transformations require applicable equivalence evidence, including numerical semantics; approximate transformations require declared error and held-out task-quality contracts.

## 7. Executable macro-neurons
Investigate replacing suitable neural subgraphs with typed reusable capabilities (mathematical functions, solvers, database operators or learned programs). Specify inputs, outputs, effects, domain, resource limits and fallback. Distinguish differentiable operators, operators with justified surrogate gradients and non-differentiable capabilities selected by a learned policy. Train surrounding representations or routing only with validated objectives. Do not infer that a capability can replace a neural subgraph merely because both solve similar tasks. ACE records reusable verified procedures; RustedDuck stores versioned capability references.

## 8. Multiobjective evolutionary optimization
PhysalisMe/CrocEvolve searches bounded combinations of structure, rank, sparsity, feature interactions, quantization, replacement and adaptation parameters. Optimize Pareto tradeoffs among task error, retained parameters, actual persistent bytes, physical memory traffic, critical-path span, CPU time, energy where measurable and search/training cost. Hard gates enforce quality, correctness, permissions and resource budgets. Parameter count is not a substitute for measured traffic or latency. Use independent holdouts, equal search budgets, reproducible seeds and ablations. CrocSHAP provides diagnostic proposals, not causal proof. Include amortization and failed candidates.

## 9. Integration with memory and sequential dependency research
CROCMEMORY.md defines traffic per hierarchy boundary, packed-domain execution and measured bandwidth constraints. CROCSEQUENCE.md defines work/span, guarded composition, shared DAGs and demand streaming. Use these existing contracts as optimization objectives and candidate generators. Train for structures that reduce actual bytes and dependency costs rather than only nominal FLOPs. Composition may densify; sparse kernels may incur metadata and irregular access overhead. Autoregressive token dependencies are not eliminated by weight restructuring alone. Measure prefill and decode separately.

## 10. Scientific research inventory
Audit primary papers, reference implementations and licenses before adoption:
- The Lottery Ticket Hypothesis: https://arxiv.org/abs/1803.03635 — trainable sparse subnetworks.
- Rigging the Lottery: https://arxiv.org/abs/1911.11134 — dynamic sparse training.
- Learning both Weights and Connections: https://arxiv.org/abs/1506.02626 — pruning and retraining.
- Deep Compression: https://arxiv.org/abs/1510.00149 — pruning, quantization and coding.
- Learning Structured Sparsity in Deep Neural Networks: https://arxiv.org/abs/1608.03665 — structured sparsity regularization.
- Learning Efficient Convolutional Networks through Network Slimming: https://arxiv.org/abs/1708.06519 — channel-level sparsity.
- Learning Compressed Transforms with Low Displacement Rank: https://arxiv.org/abs/1810.02309 — learned algebraically structured transforms.
- Monarch: Expressive Structured Matrices: https://arxiv.org/abs/2204.00595 — structured matrix factorization.
- Distilling the Knowledge in a Neural Network: https://arxiv.org/abs/1503.02531 — teacher/student transfer.
- DreamCoder: https://arxiv.org/abs/2006.08381 — reusable program discovery.
Prioritize Monarch and low displacement rank for QICE compatibility. These papers do not establish the proposed integrated recursive extraction loop, CPU-only training efficiency or universal lossless compression.

## 11. Experimental and promotion gates
Begin with small matrices and individual layers, then bounded model blocks, then end-to-end checkpoints. Compare unchanged reference, post-training compression, structure-aware adaptation and recursive extraction under matched quality and compute budgets. Include random or conventional search baselines and ablate attribution, algebraic reductions and evolutionary feedback. Measure reconstruction error, logits and task fidelity, retention, parameter count, actual bytes, peak RAM, bytes/token, work/span, CPU latency, training time and energy where available. Test out-of-distribution tasks, numerical edge cases, repeated consolidation and rollback. Promote only after independent validation; preserve reference fallback within the deployment budget or reject the configuration. Account for all required adaptation assets under 100 GB.

## 12. Status and research hypothesis
The hypothesis is that structure-aware adaptation combined with verified algebraic replacement and bounded evolutionary search can improve verified problem-solving capability per physical CPU operation, byte and joule compared with post-training compression alone. This is falsifiable, not an established result. Source audits, exact structural penalties, gradient contracts, model compatibility, CPU training practicality and comparative benchmarks remain open. No new implementation, database, CI or mandatory accelerator is introduced.
