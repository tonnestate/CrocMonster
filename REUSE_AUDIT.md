# CrocMonster Reuse Audit (CROC-001)

Date: 2026-12-22. Architecture revision: `e3373d2`. Machine-readable results: [CAPABILITY_REGISTRY.toml](CAPABILITY_REGISTRY.toml).

**Result:** RustedDuck already provides most of the exact algebra, graph, retrieval, versioning and persistence that CrocMonster needs. The audit found no usable code for neural inference, tokenisation or attention. The audit is **not complete**; section 5 lists the gaps.

## 1. Scope and method

All 13 architecture documents were read in full. Sources were then compared by contract. RustedDuck modules were tested on 2026-12-22 with an existing release test binary, one module at a time. The binary was built in the same minute as commit `d80fcd0e`. No new build, full test suite, CI run or benchmark was started.

| Source | Revision | What was checked |
|---|---|---|
| RustedDuck | `d80fcd0e`, branch `integrate/tests-20261210` | Interfaces read, 26 module filters run, 0 failures |
| CogC | `0934376` | Source layout and schemas; tests not run |
| PhysalisMe | `448a3b1`; unmerged `7cb1bcc`, `8cd8aee` | Source structure; tests not run |
| PNP-001 | file hashes in the registry | Lean text of four files; not rebuilt |
| YM-001 | `577f0bc` | Register entries; not rebuilt |
| QICE | FruitStack-Eval `35db8d45fb` | Files located, contents not audited |
| ACG | FruitStack-Eval `e6ebe19215` | One related commit located, code not identified |
| ACE | CherryMe, PlumMe | Handoff note only; it calls itself a proposal, not a release |
| ZOMBIE | `9cf6ad7` | README: a prompt-injection test harness, not an inference corrector |

## 2. Reusable capabilities

| Area | Existing owner | Status | Limit |
|---|---|---|---|
| GF(2) vectors, rank, kernels, affine counts, Gauss sums | RustedDuck `gf2` | validated | AND and popcount were missing; added on 2026-12-22 for M1 |
| GF(3) vectors | RustedDuck `gf3` | validated | At most 128 trits per vector |
| Exact tensor trains, repeated transitions | RustedDuck `tensor`, `composition` | validated | Integers only |
| Rational basis, Krylov closure | RustedDuck `basis`, `observable` | validated | Modules are private |
| Column encodings | RustedDuck `predicate` | validated | Integer columns |
| Weighted graphs, personalised PageRank | RustedDuck `graph` | validated | f64 scores |
| Hybrid and sparse retrieval | RustedDuck `hybrid`, `sparse_vector` | validated | HNSW is approximate |
| Context planning with C0–C5 | RustedDuck `version/context` | validated | Works on bytes, not tokens |
| Versioned store and durable SQL | RustedDuck `version`, `database` | validated | Durable database runs on Unix only |
| Native column kernels | RustedDuck `native` | validated | Needs AVX2 and BMI2; assembly built on Linux only |
| Native code generation | RustedDuck `native_jit` | implemented | Linux x86-64 only |

"Validated" means the module tests passed. It is no statement about speed.

This RustedDuck version has already been tuned. CrocMonster uses its optimised paths as they are and does not rebuild them. The audit runs checked results only; they did not record which internal path was taken.

## 3. Formal results

- **QuantumMorpher:** `VERIFICATION.txt` records a clean Lean run with standard axioms. This covers the source hash named there. The copy in PNP-001 is a different file and was not rebuilt.
- **T362 selection reconstruction:** the Lean text contains no `sorry` and no axiom declaration. No build log was checked, so it is listed as research-only.
- **YM weighted step:** the YM-001 register lists it as proved, conditional on Grover squaring (`REGISTER.md:247`).

No mathematical result was changed or reopened. These results supply contracts, not runtime code.

Some titles cited in the architecture differ from the PNP-001 files, for example T141, T368, T372 and T384. Check the source statement before relying on such a citation.

## 4. Architecture findings

**Relations.** AAC is the overall computation principle. MoA extends CrocSelect and CrocIR; it is not a second router. ASR corresponds to CrocSymbol, a contract over CogC CIR and CrocIR. ASA corresponds to CrocAttention inside CrocCore. CrocAtlas supplies candidates and evidence through RustedDuck, CrocSymbol and CrocGraph.

**Overlaps**

| Overlap | Resolution in [INTERFACES.md](INTERFACES.md) |
|---|---|
| Selection in CrocSelect, MoA, CrocLearn, CrocScheduler, PhysalisMe | CrocSelect decides; the others supply data or execute |
| Caching in CrocCache, ACG, ACE, RustedDuck | RustedDuck stores persistent state; components keep only rebuildable caches |
| Compression in QICE, ACG, CrocSymbol, CogC | Shared algebra stays in RustedDuck; each keeps only its own encoding policy |
| CIR, CrocIR, CrocALU IR | CrocIR is the only executable IR; CIR stays the context format |
| CrocMemory: knowledge layer in ARCHITECTURE.md, traffic control in CROCMEMORY.md | Name conflict; needs an owner decision |

**Cycles**

| Cycle | Break |
|---|---|
| CrocSelect → measurements → PhysalisMe → CrocSelect | PhysalisMe runs offline and publishes a versioned policy |
| CogC ↔ CrocCore through the tokenizer | One separate tokenizer contract used by both |
| CrocAtlas ↔ CrocGraph ↔ CrocSelect | Atlas and Graph return candidates and never call CrocSelect |
| CrocSymbol ↔ CrocIR | Symbols refer to IR hashes; CrocIR does not know symbols |

## 5. Gaps and blockers

1. **RustedDuck revision:** decided by the owner on 2026-12-22: use the newest version. That is `d80fcd0e` on `integrate/tests-20261210`. `main` (`ae0eddf3`) is one day newer but adds only a document and lacks 31 commits, including the native kernels.
2. **Licence:** RustedDuck is private and proprietary, while CrocMonster is public. The public repository may refer to it but must not contain its code.
3. **Licences not detected:** PhysalisMe, PNP-001, YM-001, FruitStack-Eval and ZOMBIE. No code may be copied from them before this is settled.
4. **Windows and SSE2:** the durable database refuses to open on non-Unix systems. An SSE2-only build was not tested.
5. **QICE and ACG:** contents were not audited. Parts in PNP-001 were skipped at the owner's direction.
6. **Not confirmed:** spatial indexes, strongly connected components, community detection and CPU affinity. Some text matches remain unexamined, so absence is not proved.
7. **Models:** no model has been selected.

## 6. Reuse decisions

| Decision | Capabilities |
|---|---|
| Adopt | GF(2), GF(3), tensor trains, graphs, retrieval, context planning, persistence |
| Extend the owner | AND and popcount, SSE2 kernels, narrow exports for private modules |
| Reference only | CogC Python, PhysalisMe, Lean sources |
| Hold | QICE, ACG, ACE |
| Build after approval | CrocIR, hardware profile, resource bounds, tokenizer, inference, attention state |
