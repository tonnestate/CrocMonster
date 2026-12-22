# CrocEvolution — Native Evolutionary Optimization and Recursive Attribution

**Version 1.0** — Companion to ARCHITECTURE.md v1.4, DEVELOPMENT.md, CROCTUNE.md and CROCRESEARCH.md.

## 1. Objective
Integrate TPOT-inspired evolutionary feature engineering, model tuning and pipeline optimization with recursive SHAP-inspired attribution across typed computational graphs. Optimize CrocMonster's information processing, not merely its neural weights. CPU-only operation, native Rust and assembly hot paths, SSE2 fallback, single persistence and the 100 GB deployment limit remain mandatory.

## 2. Reuse-first and canonical ownership
Audit PhysalisMe, existing TPOT/TPOT2 integrations, scikit-learn references, prior feature-engineering and SHAP experiments, T11/T41 algebraic transformations and the shared capability registry. Historical internal references are audit leads, not verified implementations. CrocEvolve is the evolutionary capability interface backed by PhysalisMe, not a second evolutionary engine. CrocSHAP owns attribution contracts and reuses canonical mathematical kernels. RustedDuck owns persistence; CrocIR owns typed computation graphs; CrocCompile owns native lowering. Apply DEVELOPMENT.md before writing code.

## 3. TPOT-inspired evolutionary search
Use TPOT as a behavioral and scientific reference: https://github.com/EpistasisLab/tpot and https://arxiv.org/abs/1601.07925. Audit version-specific search algorithms, graph representation, operators, dependencies and licensing. Implement native orchestration in Rust and benchmark assembly kernels rather than translating the entire Python stack. Search typed pipeline graphs containing feature selection, feature construction, preprocessing, estimators, hyperparameters, algebraic transformations, solver selection, scheduling and executable algorithms. Enforce shape, domain, type, effect and resource contracts. Use bounded population initialization, mutation, crossover, selection and termination. Invalid candidates are rejected before execution. No guarantee of global optimality.

## 4. Multiobjective fitness and validation
Use measured held-out task quality, latency, peak memory, data movement, energy where measurable, model size and search cost. Correctness, permissions, resource limits and required quality are hard gates. Maintain a Pareto frontier; NSGA-II is a candidate reference, not a mandatory second engine. Use deterministic seeds, versioned datasets, nested validation or independent holdouts, leakage-safe preprocessing, fair candidate budgets and final untouched tests. Distinguish stochastic performance estimates from exact mathematical correctness. Include search overhead and amortization in end-to-end comparisons.

## 5. Native execution and feature engineering
Represent feature subsets with bitsets; use AND/OR/XOR, population count with fallback, SIMD and bitslicing where applicable. Use bounded typed mutations and crossover with structural validity checks. Evaluate independent candidates using CrocScheduler under memory and concurrency limits. Reuse QICE/PNP exact reductions, ACG graph sharing, CrocCache and CrocIR equality saturation where their assumptions hold. Preserve feature lineage, domains, transformations, parameters and dataset versions. Use native tree traversal and attribution kernels only after reference parity and measured benefit. Assembly does not remove combinatorial search complexity.

## 6. CrocSHAP attribution contract
Reference SHAP as cooperative-game attribution, not proof of causation. Define players, output or utility, baseline/background distribution, coalition value function and missing-feature semantics explicitly. Distinguish conditional and interventional games; correlated features can yield different valid attributions. For n players, exact Shapley attribution sums marginal contributions over subsets with factorial weights. Use exact small-instance reference calculations, TreeSHAP where its model and semantics apply, and bounded approximation with error diagnostics elsewhere. Do not equate feature importance with causal effect or safe removability.

## 7. Recursive and graph-based attribution
Research attribution across input features, constructed features, operators, shared subgraphs, model outputs and execution decisions. CrocIR and ACG supply typed dependency graphs and lineage. Investigate Shapley Flow and hierarchical coalition games; define boundary semantics, conservation/efficiency where applicable, shared-node accounting and interaction allocation. Do not simply add local SHAP values across graph levels. Distinguish attribution of prediction quality from attribution of runtime or memory costs; each requires its own utility game. Validate against exact small DAGs including shared dependencies, correlated inputs, nonlinear transformations and interactions. Recursive attribution is a research obligation, not an established theorem.

## 8. Attribution-guided feature and algorithm discovery
Feed validated attribution and interaction signals into PhysalisMe as search proposals: construct candidate features, combine interacting variables, investigate redundant operators and propose algebraic simplifications. Use QICE, PNP and YM capabilities only within their verified domains. Candidate symbolic identities require exact proof or counterexample search; statistical relationships require independent empirical validation. Low attribution alone never authorizes removal. Test ablations, retraining and regression before promoting any change. Avoid feedback leakage by separating attribution-guided search from final evaluation.

## 9. Closed evolutionary feedback loop
CrocEvolve/PhysalisMe proposes typed candidates; CrocCompile/CrocALU executes them; CrocSHAP analyzes contributions and interactions; shared mathematical capabilities propose reductions; Lean and CrocBounds verify applicable exact contracts and limits; CrocLearn evaluates and promotes candidates; RustedDuck/ACE retains validated artifacts and procedures. Feed results into subsequent bounded generations. CrocTune handles neural adaptation and CrocSoup compatible consolidation under separate validation gates. CrocResearch may supply sourced research inputs but retrieved material never grants execution authority. No uncontrolled self-modification or arbitrary generated native code.

## 10. Scientific research inventory
- TPOT: https://arxiv.org/abs/1601.07925
- SHAP: https://arxiv.org/abs/1705.07874
- TreeSHAP: https://arxiv.org/abs/1802.03888
- Shapley-Taylor Interaction Index: https://arxiv.org/abs/1902.05622
- Shapley Flow: https://arxiv.org/abs/2010.14592
- DreamCoder: https://arxiv.org/abs/2006.08381
- NSGA-II: https://doi.org/10.1109/4235.996017

Audit primary papers, implementation versions and licenses before adoption. DreamCoder motivates reusable program discovery, not an assertion that it implements TPOT-style genetic evolution. Investigate higher-order interaction methods and graph attribution without assuming their equivalence.

## 11. Implementation and benchmark gates
First audit existing implementations and establish TPOT/scikit-learn/SHAP reference fixtures. Implement a minimal native typed evolutionary search using existing PhysalisMe capabilities. Validate feature lineage, mutation and crossover, estimator parity and exact small-game attribution. Add graph attribution only after its mathematical contract is defined. Compare fixed pipelines, random search, conventional evolutionary search and attribution-guided evolution at equal budgets. Measure held-out quality, search efficiency, attribution error, stability, wall time, CPU cycles, peak RAM and persistent storage. Ablate algebraic reductions, cache reuse, SIMD and attribution feedback separately. Include adversarial leakage, shared graphs, correlated features, failed candidates and rollback tests.

## 12. Status and limitations
Specification only. Source audit, native implementation, recursive attribution definition, equivalence checks and comparative benchmarks remain open. TPOT does not guarantee a global optimum; SHAP does not establish causality; exact general Shapley calculations may be exponential. No unverified P versus NP or Yang–Mills result is assumed. No additional database, mandatory GPU, cloud, Python runtime, MCP, code or CI is introduced.
