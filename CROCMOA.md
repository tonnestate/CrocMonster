# CrocMoA — Mixture of Arts

**Version 1.0** — Research specification; companion to ARCHITECTURE.md and existing CrocMonster documents.

## 1. Architectural principle
Mixture of Arts (MoA) is the project working name for adaptive composition of neural, symbolic, algebraic, statistical, graph-based and executable capabilities. Adaptive Algebraic Computing (AAC) remains the underlying computation principle. MoA extends the existing CrocSelect policy and CrocIR execution contracts, not a second router or engine. RustedDuck remains the sole persistence owner. CPU-native Rust/assembly, SSE2 fallback and the 100 GB deployment budget remain mandatory.

## 2. Mixture of Arts versus Mixture of Experts
Conventional MoE activates learned neural experts. MoA additionally considers typed mathematical operators, database queries, verified algorithms, statistical models, graph operations and research capabilities. These are not interchangeable without explicit input/output, quality, effect, resource and numerical contracts. CrocSelect selects admissible capabilities; CrocScheduler executes; CrocBounds and existing verification mechanisms enforce contracts. Measure total routing, conversion, execution and verification costs. No universal superiority claim.

## 3. Adaptive internal language
CrocSymbol is a functional contract extending CogC CIR and CrocIR, not a third independent IR. Distinguish lexical symbols (bytes/text), semantic symbols (concepts/evidence), algebraic symbols (expressions/structures) and executable symbols (typed capability references). Preserve exact identifiers, numbers, provenance, scope and mandatory information. Define reversible encoding where exact recovery is required; semantic abstraction must declare losses. Keep pretrained tokenizer compatibility unless a validated adaptation or retraining establishes a new interface.

## 4. Executable adaptive symbol tables
Investigate Re-Pair, Sequitur, FSST, LZ78/LZW, Brotli and Zstandard dictionaries, Huffman, FSE/ANS and minimal perfect hashing as representation references. Repeated operator sequences may receive canonical symbols referencing ACG structures and ACE capabilities. Store versioned definitions, types, dependencies, expansion rules and costs in existing RustedDuck structures. Prevent cyclic expansion and stale references; bound expansion depth. Symbol compression alone does not reduce computation. Fuse, memoize or eliminate operations only under applicable contracts. Compare dictionary overhead and direct compressed-domain execution with reference representations.

## 5. Adaptive sparse attention
CrocAttention specifies existing CrocCore attention interfaces. Distinguish local sliding windows, global anchors, content-selected sparse attention, grouped-query attention and latent KV compression. Mistral 7B v0.1 uses GQA and sliding-window attention; DeepSeek-V3 uses MLA and MoE; DeepSeek-V3.2 investigates learned sparse attention. Audit exact model versions and primary sources before implementation. DeepSeek-V4 hierarchical attention claims from prior discussion require independent source verification. Preserve causal masking, position encoding, cache semantics and reference behavior. Sparse selection and latent compression may require training; no drop-in equivalence assumption.

## 6. Algebraic attention
Investigate QICE structured factorization, Walsh-Hadamard transforms, ACG shared computations, Lighthouse certified support reduction, graph relevance and bounded candidate selection. Softmax is nonlinear; low-rank logits do not imply low-rank attention output. PageRank and learned indexers are heuristic unless a separate certificate establishes safe elimination. For normalized attention with omitted probability mass delta and value norms bounded by M, renormalized retained attention differs by at most 2*M*delta in the same norm, provided retained mass is positive. Obtaining a cheap valid delta bound remains a research task. Compare exact and approximate contracts separately.

## 7. Seven levels of sparsity
Coordinate weight sparsity (CrocNeural), expert activation (CrocSelect), attention sparsity (CrocCore), symbolic compression (CrocSymbol), knowledge retrieval (CrocGraph/CogC), algebraic dependency elimination (PNP/QICE) and physical data movement (CrocMemory). These effects overlap and must not be multiplied as independent speedups. Track actual bytes, work, span, quality and total overhead.

## 8. Hierarchical knowledge and context
L0 active tokens and states; L1 compressed symbolic or latent context; L2 semantic evidence in RustedDuck/CogC; L3 algebraic identities and proof references; L4 executable ACE capabilities. These are logical levels, not additional databases or mandatory serial stages. Define retrieval, provenance, versioning, access, promotion, eviction and fallback. Preserve CogC fidelity gates and mandatory evidence. Latent state is not automatically recoverable or interpretable.

## 9. Specialized algorithm inventory
Reuse-first audit of compression and indexing: Roaring bitmaps, Elias-Fano, Gorilla, PForDelta, Bloom/XOR/Cuckoo filters, Count-Min Sketch, HyperLogLog, MinHash, SimHash, LSH, KLL and reservoir sampling. Search and selection: greedy/lazy greedy, submodular optimization, branch-and-bound, A*, beam search, knapsack, set cover, dynamic programming, union-find, Dancing Links, MCTS and bandits. Structural representations: BDD, ZDD, AIG, SDD, d-DNNF, e-graphs, hash consing, tensor trains, Kronecker factors, WHT, Mobius transforms, finite-state transducers and wavelet trees. Adaptive organization: splay trees, adaptive radix trees, TinyLFU, ARC, CLOCK-Pro, learned indexes, context tree weighting, PPM and grammar induction. Assign existing canonical owners; add only demonstrated gaps. Probabilistic filters and sketches cannot replace exact proof. Greedy approximation guarantees require their actual hypotheses.

## 10. Scientific reference inventory
Audit primary papers and licenses:
- DeepSeek-V3: https://arxiv.org/abs/2412.19437
- DeepSeek-R1: https://arxiv.org/abs/2501.12948
- Mistral 7B: https://arxiv.org/abs/2310.06825
- Mixtral: https://arxiv.org/abs/2401.04088
- GQA: https://arxiv.org/abs/2305.13245
- KIVI: https://arxiv.org/abs/2402.02750
- StreamingLLM: https://arxiv.org/abs/2309.17453
- Byte Latent Transformer: https://arxiv.org/abs/2412.09871
- Coconut: https://arxiv.org/abs/2412.06769
- Large Concept Models: https://arxiv.org/abs/2412.08821
- Native Sparse Attention: https://arxiv.org/abs/2502.11089
- Linformer: https://arxiv.org/abs/2006.04768
- Performer: https://arxiv.org/abs/2009.14794
- Longformer: https://arxiv.org/abs/2004.05150
- BigBird: https://arxiv.org/abs/2007.14062
- Token Merging: https://arxiv.org/abs/2210.09461 (vision reference, not automatic language transfer)
- MatFormer: https://arxiv.org/abs/2310.07707
Also audit Sequitur, Re-Pair, FSST, ANS, submodular maximization, TinyLFU, equality saturation and context tree weighting. These are research leads, not verified compatibility or novelty claims.

## 11. Interface inventory
Review the proposed functional contracts CrocAttention, CrocSymbol, CrocTokenizer, CrocExpert, CrocState, CrocDecode, CrocEmbed, CrocReward, CrocVerify, CrocData, CrocTools and CrocAPI against existing owners. No automatic creation of twelve modules or engines. Specify typed boundaries, state lifecycle, cancellation, permissions, numerical fidelity, model/tokenizer compatibility and versioning before implementation. CrocExpert is the capability contract of MoA; CrocSelect remains the selection owner.

## 12. Analytical attention model
For n original positions, nominal compression c and retained fraction s, let m=ceil(n/c), k=max(1,ceil(m*s)). A simplified noncausal dense attention comparison counts n^2 versus m*k position pairs. At n=8192, c=4, s=0.25, this gives 67,108,864 versus 1,048,576 pairs, a 64-fold reduction in this proxy only. Causal attention, decode, variable patch sizes, hidden dimensions, indexer work, symbol encoding, reconstruction, training and memory traffic require separate accounting. No 64-fold runtime claim.

## 13. Benchmark gates and status
Compare unchanged reference, symbolic compression, sparse attention, latent compression, MoA routing and combined plans under equal quality and hardware budgets. Separate prefill and decode; measure fidelity, verified task success, actual bytes, latency, span, routing overhead, training cost, retention and rollback. Test rare symbols, multilingual input, exact mathematics, long-range dependencies and adversarial relevance. Audit existing implementations and primary literature first. No demonstrated superiority over DeepSeek or Mistral, universal lossless compression, new code, database or CI. Research phase remains open.
