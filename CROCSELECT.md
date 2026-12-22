# CrocSelect — Algebraic and Amortized Algorithm Selection

**Version 1.0** — Companion to ARCHITECTURE.md v1.5, DEVELOPMENT.md, CROCEVOLUTION.md, CROCMEMORY.md, CROCSEQUENCE.md and CROCNEURAL.md.

## 1. Objective and ownership
Optimize the optimizer itself: select a suitable execution strategy without spending more resources than the selection saves. CrocSelect is the specification of the existing adaptive capability-selection policy, not a second router, optimizer or execution engine. PhysalisMe owns evolutionary search, CrocBounds owns resource contracts, CrocScheduler owns execution scheduling, CrocIR owns typed plans, and RustedDuck owns persistent profiles. CPU-only Rust/assembly, SSE2 fallback and the 100 GB deployment limit remain unchanged.

## 2. Formal selection problem
For task x, hardware state h and admissible algorithms A_i, define C(A_i,x,h) as a specified cost subject to correctness, quality, permissions and resource constraints. The ideal selector minimizes this cost, but evaluating every candidate can defeat the objective. For a latency improvement require T_select + T_execute + T_verify + T_other < T_reference, with comparable semantics and quality and all overhead counted. Selection need not be faster than execution itself if the total still improves on the reference. For other objectives use consistent units or Pareto comparisons. Include failure, fallback, compilation and learning costs. Not every algorithm-selection problem is NP-hard; complexity depends on the candidate representation, cost oracle and constraints.

## 3. PNP reuse-first inventory
Audit residual-state compression, semantic quotients, interface reduction, Lighthouse support reduction, Fast-Forwarding and applicable structural bounds from PNP-001. Reuse QICE compact representations, ACG shared structures and CrocIR guarded equivalences. Group plans only when their observable semantics and relevant cost distinctions are preserved. Semantic equivalence alone does not imply identical performance. Historical results require source, theorem, hypothesis and fixture audits. No general P=NP claim or universal efficient selection guarantee is assumed.

## 4. Certified elimination and branch-and-bound
For a scalar minimization objective, if L_i <= C_i <= U_i are valid bounds for admissible candidates, eliminate j when L_j > min_i U_i. The upper bound must correspond to a feasible candidate or certified feasible completion. Equality requires explicit tie handling. Bounds must include relevant overhead and apply to the current task, hardware and versions. Use inexpensive bounds first; refine only when the expected benefit warrants it. Distinguish deterministic certificates from statistical estimates. Predicted costs alone cannot justify guaranteed elimination. Worst-case search may remain exponential.

## 5. Learned cost models
Use existing classical ML and bounded policy learning to predict latency, traffic, memory, success and uncertainty from task structure, hardware, cache state and prior measurements. Compare simple rules, trees and incremental estimators before complex models. CrocSHAP diagnoses useful features and interactions under defined utility games; attribution does not prove causality. Calibrate predictions on held-out workloads, detect distribution shift and fall back when uncertainty is excessive. Preserve hard resource and correctness gates independently of learned scores.

## 6. Amortized selection and persistent reuse
Persist validated decision rules, cost profiles and typed execution plans in RustedDuck/ACE. Cache keys include task equivalence class, input constraints, model/operator versions, hardware, numerical contract and relevant runtime state. Reuse only within validated applicability domains. Invalidate stale profiles. If one-time optimization costs K and each subsequent invocation saves s > 0 after lookup, verification and execution overhead, break-even requires N*s > K under stationary assumptions. Track actual reuse, drift, maintenance and failed predictions rather than assuming amortization.

## 7. Bounded adaptive selection
Start with a safe baseline and cheap eligibility tests. Retrieve applicable validated plans, prune by certified bounds, rank remaining candidates with calibrated predictors, and refine only within an explicit budget. Allow early termination, abstention and baseline fallback. PhysalisMe may optimize selection policies offline or within authorized bounded online learning. Separate exploration from production execution. Never recursively invoke unrestricted optimization to choose an optimizer. Define termination and maximum selection depth.

## 8. Native compilation of selection policies
Investigate compact decision trees, rule tables, bitsets and algebraically structured predictors. CrocNeural may train policies for compact representations; CrocIR/CrocCompile lower validated policies to shared native Rust/assembly kernels. Preserve decision semantics, guard domains and fallback behavior. Compare compiled policies with simple interpreters and direct heuristics; compilation is justified only by measured amortized benefit. No arbitrary generated native code or duplicate policy engine.

## 9. Scientific research inventory
Audit primary literature and reference implementations:
- Rice, The Algorithm Selection Problem (1976), https://doi.org/10.1016/S0065-2458(08)60520-3
- SATzilla: Portfolio-based Algorithm Selection for SAT, https://arxiv.org/abs/1111.2249
- Auto-WEKA: Combined Selection and Hyperparameter Optimization of Classification Algorithms, https://arxiv.org/abs/1208.3719
- Sequential Model-Based Optimization for General Algorithm Configuration, https://doi.org/10.1007/978-3-642-25566-3_40
- Learning to learn by gradient descent by gradient descent, https://arxiv.org/abs/1606.04474
- Ansor: Generating High-Performance Tensor Programs for Deep Learning, https://www.usenix.org/conference/osdi20/presentation/zheng
- ASlib: A Benchmark Library for Algorithm Selection, https://arxiv.org/abs/1506.02465
These are research leads, not verified compatibility or novelty claims. Distinguish algorithm selection, configuration, portfolio scheduling, meta-learning and amortized optimization.

## 10. Integration contract
CogC and CrocIR describe task requirements; CrocHAL supplies hardware measurements; CrocBounds filters infeasible plans and supplies valid bounds; RustedDuck retrieves applicable profiles; the existing adaptive policy ranks admissible plans; CrocScheduler executes; verification records outcomes; PhysalisMe improves policy candidates; CrocSHAP diagnoses interactions; CrocNeural and CrocCompile investigate compact native selectors. CROCMEMORY and CROCSEQUENCE supply traffic and span metrics. Use canonical capability ownership and no additional persistence or optimizer.

## 11. Benchmark gates
Compare fixed baseline, simple heuristic, exhaustive oracle on small instances, learned selector, certified pruning, persistent reuse and compiled policy under matched tasks and budgets. Measure selection latency, total latency, regret relative to feasible oracle, quality, failure/fallback rates, calibration, pruning correctness, training/search costs, memory traffic, peak RAM and amortization break-even. Include unseen tasks, hardware changes, stale profiles, cold starts, adversarial cost estimates and cases where selection is unnecessary. Ablate each mechanism. Count all overhead and report uncertainty. Promote only when end-to-end benefit is demonstrated.

## 12. Status
The research hypothesis is that certified structural reductions, learned cost models, persistent reuse and compact native policies can reduce amortized selection overhead while preserving admissibility and improving end-to-end performance. Source audits, exact applicability, implementation and comparative benchmarks remain open. No general polynomial-time selection guarantee, new code, database or CI is introduced. This is an intermediate research specification, not a final architecture freeze.
