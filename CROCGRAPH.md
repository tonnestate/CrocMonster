# CrocGraph — Graph-Based Knowledge and Execution Prioritization

**Version 1.0** — Companion to ARCHITECTURE.md, DEVELOPMENT.md, CROCRESEARCH.md, CROCMEMORY.md, CROCSEQUENCE.md, CROCNEURAL.md and CROCSELECT.md.

## 1. Objective and ownership
Reuse RustedDuck as the canonical graph persistence and computation layer. CrocGraph is a functional interface, not another database or graph engine. Distinguish graph construction, graph algorithms and semantic evaluation. The existing PageRank implementation reported by the project owner must be audited before extension. Preserve CPU-native Rust/assembly, SSE2 fallback and the 100 GB deployment budget.

## 2. PageRank and personalized relevance
For a row-stochastic transition matrix P, damping 0 < alpha < 1 and normalized nonnegative personalization vector v, solve r = alpha P^T r + (1-alpha)v. Define edge direction, weights, dangling-node handling, convergence tolerance and iteration limits. Personalized PageRank uses task-specific seeds rather than global importance. Keep global and personalized rankings distinct. Scores are heuristic relevance signals, not proof, truth, causal importance or measured utility.

## 3. Cross-component applications
- CrocResearch: rank sources and citation neighborhoods while preserving evidence quality, contradictory claims and provenance.
- CogC: prioritize task-relevant knowledge under token budgets; never discard mandatory C0/C1 information based on ranking.
- CrocSelect: rank admissible execution candidates using historical evidence, not as a substitute for certified bounds or measured cost.
- CrocMemory: investigate graph centrality as a cache-admission feature alongside access frequency, bytes, locality and measured benefit.
- CrocNeural: propose structurally central neural components for independent evaluation.
- CrocSHAP: propose interaction neighborhoods; centrality is not Shapley attribution and cannot certify locality.
- CrocEvolve: prioritize candidate research and optimization paths under bounded budgets.
- ACG: identify heavily shared algebraic structures; preserve exact equivalence contracts.
- PNP: prioritize dependency subgraphs without confusing heuristic ranking with certified support elimination.
- CrocCompile: prioritize reusable operators for compilation based on centrality, actual demand and amortization.

## 4. Graph construction and Graphify
Investigate Graphify and graphify-rs (https://github.com/TtTRz/graphify-rs) as reference candidates for source-code AST extraction, symbol resolution, dependency extraction, document relationships, community detection and incremental updates. Audit actual capabilities, versions, licenses and dependencies. Reuse existing RustedDuck and FruitStack extractors first. Do not import a complete parallel graph stack or require external AI services. Semantic extraction may use CrocCore under bounded budgets; retain source spans and distinguish explicit relationships from inferred ones. Dynamic dispatch, macros and unresolved symbols require uncertainty markers.

## 5. Graph algorithm inventory
Audit existing implementations before adding any capability:
- Personalized PageRank and incremental PageRank for task-specific and changing graphs.
- HITS for hub and authority scores.
- Leiden for community detection.
- Tarjan SCC for strongly connected components and condensation DAGs.
- Betweenness centrality for bridge-node analysis, with bounded approximation where justified.
- Label propagation for graph-based grouping or classification.
- Graph diffusion for relevance propagation.
- Weisfeiler–Lehman refinement for structural fingerprints, not a general graph-isomorphism certificate.
- Graph coarsening for multilevel representations, connected to QICE, ACG and PNP.
- Reachability, bounded neighborhood queries, path search and cycle detection for dependency analysis.
Maintain one semantic contract per capability. Choose algorithms by actual graph type, objective and measured costs.

## 6. Typed graph and evidence semantics
Represent versioned nodes and edges with stable identifiers, type, direction, weight, provenance, validity and confidence where applicable. Distinguish calls, imports, mathematical dependencies, citations, evidence support, contradiction, semantic similarity and execution observations. Do not collapse incompatible relations into a single unqualified transition matrix. Preserve original evidence in RustedDuck and enforce access boundaries. Treat inferred edges as hypotheses, not established facts.

## 7. Incremental computation and compression
Reuse RustedDuck storage, shared sparse graph kernels and ACG canonicalization. Investigate warm starts, local residual propagation and incremental graph updates; compare against full recomputation and bound approximation errors. Graph coarsening must declare preserved observables, lifting maps and error contracts. SCC condensation preserves reachability between components but does not automatically preserve PageRank. Exact PNP quotients and Lighthouse reductions apply only under their verified hypotheses. Account for index maintenance, edge metadata and graph construction costs.

## 8. Task-conditioned graph execution
CogC and CrocIR supply task seeds and admissible relation types. RustedDuck retrieves the relevant graph snapshot and computes bounded ranking or traversal. CogC selects evidence within its fidelity contract; CrocSelect consumes ranking as one feature alongside certified bounds and calibrated cost models. CrocScheduler enforces execution budgets. PhysalisMe optimizes weighting and damping policies using independent validation. Cache rankings only with graph version, seeds, relation policy and algorithm parameters. Fall back to direct lookup or baseline selection when graph overhead outweighs benefit.

## 9. Scientific reference inventory
Primary-source audit required before implementation:
- Page et al., The PageRank Citation Ranking: Bringing Order to the Web (1999).
- Haveliwala, Topic-Sensitive PageRank (2002), https://doi.org/10.1145/511446.511513
- Andersen, Chung and Lang, Local Graph Partitioning using PageRank Vectors (2006), https://doi.org/10.1109/FOCS.2006.44
- Kleinberg, Authoritative Sources in a Hyperlinked Environment (1999), https://doi.org/10.1145/324133.324140
- Traag et al., From Louvain to Leiden (2019), https://doi.org/10.1038/s41598-019-41695-z
- Tarjan, Depth-First Search and Linear Graph Algorithms (1972), https://doi.org/10.1137/0201010
- Brandes, A Faster Algorithm for Betweenness Centrality (2001), https://doi.org/10.1080/0022250X.2001.9990249
- Shervashidze et al., Weisfeiler-Lehman Graph Kernels (2011), https://www.jmlr.org/papers/v12/shervashidze11a.html
- Loukas, Graph Reduction with Spectral and Cut Guarantees (2019), https://www.jmlr.org/papers/v20/18-680.html
These references are research leads, not verified compatibility or novelty claims.

## 10. RustedDuck reuse-first audit
Locate PageRank source, tests, public API, sparse representations, weighting, convergence, parallel execution and update semantics. Inventory graph construction, traversal, SCC, community detection, centrality and incremental maintenance across existing repositories. Compare missing extraction capabilities against Graphify references. Record exact paths, commits, licenses and fixtures in the canonical capability registry. Extend the existing owner only where a demonstrated gap remains.

## 11. Benchmark and acceptance gates
Compare direct lookup, global PageRank, personalized ranking, bounded traversal and combined policies under matched task budgets. Measure extraction precision/recall, provenance fidelity, ranking utility, task success, graph update latency, total selection latency, memory traffic, peak RAM and persistent bytes. Include disconnected graphs, dangling nodes, hubs, misleading citation popularity, stale edges, adversarial inferred relationships and changing task seeds. Evaluate incremental results against full recomputation. Count graph construction and maintenance costs and amortization. No pruning based solely on centrality; preserve mandatory evidence and certified correctness constraints.

## 12. Status
RustedDuck remains the intended sole graph computation and persistence owner. Graphify-rs is an extraction reference candidate, not an adopted dependency. Whether RustedDuck already covers every required operation remains unverified pending source audit. No implementation, additional database, external AI requirement or CI is introduced. This is an intermediate research specification, not a final architecture freeze.
