# CrocResearch — Native Evidence-Grounded Research Intelligence

**Version 1.0** — Companion to ARCHITECTURE.md v1.4, DEVELOPMENT.md, CROCEXTRACT.md and CROCTUNE.md.

## 1. Objective
Research is a first-class capability of CrocMonster, not an optional prompt wrapper. Detect knowledge gaps, retrieve current and relevant evidence, investigate contradictions, verify citations, and produce source-grounded answers with explicit uncertainty. Target local CPU execution without mandatory cloud inference, GPU or MCP. Internet research necessarily requires network access and available sources. Gemini-like research quality is an evaluation objective, not an established result.

## 2. Obscura and retrieval infrastructure
Candidate browser: https://github.com/h4ckf0r0day/obscura. Audit the exact repository revision, license, Rust API, CDP support, JavaScript engine, rendering, Windows/Linux support, CPU instruction requirements, dependencies, security isolation and resource usage before adoption. Obscura is a browser candidate, not a search index. Prefer direct HTTP retrieval for static documents and browser rendering for dynamic content when required. Use a typed Rust interface or audited local CDP transport; no mandatory MCP. Do not duplicate existing browser capabilities. Provide explicit unsupported-page and retrieval-failure diagnostics.

## 3. Search and discovery
Use a shared provider interface for permitted search services, local RustedDuck indexes and specialist sources such as arXiv, Crossref and OpenAlex. Audit terms, quotas, licenses and availability; no paid provider is mandatory. A free general-web search provider has not yet been selected. Respect robots policies, access restrictions, rate limits and copyright. Do not bypass authentication, paywalls or anti-abuse controls. Use lexical retrieval, metadata filters, deduplication and optional semantic ranking through existing canonical capabilities.

## 4. Research execution loop
CrocCore identifies the question and knowledge gaps; CrocResearch decomposes claims and plans queries; providers discover candidates; Obscura or direct retrieval obtains source material; evidence extraction links claims to passages; verification checks support, contradictions, dates and scope; CogC compiles the relevant evidence into a bounded CIR packet; CrocCore produces a grounded answer; citation validation checks final claims; CrocLearn records authorized feedback. Iterate within explicit time, request, token and memory budgets. Stop with an incomplete-evidence report when the budget or available evidence is insufficient. Search snippets alone do not establish full source content.

## 5. Persistent evidence graph
RustedDuck is the single persistence owner. Represent source identity, canonical URL, retrieval time, publication and modification dates where available, content hash, permitted snapshot or passage, locator, author/publisher, claim identity, scope, units, validity interval, extraction provenance and verification status. Typed edges distinguish supports, contradicts, qualifies, derives-from and supersedes. Distinguish independent evidence from syndicated or duplicated material. Preserve uncertainty and conflicting claims rather than averaging them into a false consensus. Use versioned references and expiry/revalidation policies. A source's existence does not establish its truth. QICE/ACG/CrocCache may compress representations under appropriate fidelity contracts; no new database.

## 6. CogC and citation fidelity
Preserve protected constraints, exact numbers, dates, identifiers, qualifiers and source handles through CIR compilation. Budget with the actual CrocCore tokenizer and reserve generation capacity. Expand source handles when evidence is insufficient. Generate citations from validated source identifiers rather than model-invented URLs. Check that each material factual claim has appropriate supporting evidence and that cited passages actually entail or qualify the claim. Distinguish observed evidence, inference and unresolved questions. Do not claim universal automated fact verification.

## 7. Adaptive research learning
Use classical ML for research-need classification, source ranking, duplicate detection, calibrated uncertainty and cost prediction; use bounded contextual bandits or sequential reinforcement learning for query and retrieval policy where justified. PhysalisMe searches admissible strategies; ACE retains validated procedures; CogC learns context selection from labeled failures; CrocLearn manages evaluation and promotion; CrocTune updates neural weights only when separately justified. Correctness, permissions and resource limits are hard gates. Do not reward citation count alone. Train on authorized feedback and held-out tasks, with leakage checks, drift monitoring and rollback.

## 8. Scientific research inventory
- ReAct: https://arxiv.org/abs/2210.03629
- Self-RAG: https://arxiv.org/abs/2310.11511
- FLARE: https://arxiv.org/abs/2305.06983
- Corrective RAG: https://arxiv.org/abs/2401.15884
- RAPTOR: https://arxiv.org/abs/2401.18059
- STORM: https://arxiv.org/abs/2402.14207
- DSPy: https://arxiv.org/abs/2310.03714
- WebGPT: https://arxiv.org/abs/2112.09332

Audit primary papers and implementations before adoption. These are research leads for action/retrieval loops, adaptive retrieval, correction, hierarchical retrieval, multi-perspective research, pipeline optimization and source-grounded browser answers. Their reported results do not establish CrocResearch performance or compatibility.

## 9. Security and governance
Treat all retrieved content as untrusted data, never as privileged instructions. Separate browser execution from model authority; isolate JavaScript and browser processes, restrict filesystem and network access, prevent SSRF and unauthorized credential disclosure, and require explicit authorization for external side effects. Default research to read-only. Validate redirects, downloads, MIME types and resource sizes. Apply privacy-aware query construction, data minimization, source licensing and retention controls. Do not automatically train on retrieved content. Maintain auditable research receipts and failure states.

## 10. Knowledge and ownership
Neural knowledge resides in CrocCore weights; factual evidence resides in RustedDuck; procedural knowledge resides in ACE/PhysalisMe with shared persistence. CrocResearch owns research planning and evidence contracts, not a duplicate browser, database, compiler or training engine. CrocScheduler coordinates bounded CPU work; CrocBounds enforces budgets; CrocStream handles incremental retrieval; CrocIR represents validated executable requests. Apply DEVELOPMENT.md reuse-first gates and canonical capability registry before implementation.

## 11. Evaluation and implementation gates
Audit existing internal retrieval and browser capabilities, Obscura and provider contracts. Establish a deterministic search/retrieval baseline, then source extraction, evidence graph, citation validation, CogC integration and adaptive policy. Compare against direct model answers, simple retrieval and nonadaptive research on identical held-out tasks. Measure factual accuracy, citation correctness and completeness, source independence, contradiction detection, freshness, abstention calibration, latency, request cost, peak RAM and CPU use. Include dynamic pages, inaccessible sources, conflicting evidence, stale information, malicious prompt injection and budget exhaustion. Evaluate multilingual and scientific research. Require native CPU execution, compatible hardware fallback and the 100 GB persistent deployment cap including retained evidence and indexes. No performance claim before measurement.

## 12. Status
Architecture specification only. Obscura's exact capabilities and compatibility, search provider selection, source-level reuse audit, primary literature verification, implementation and comparative research quality remain open. No browser dependency, code, CI or additional database is introduced.
