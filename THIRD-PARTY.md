# Third-party notices

| Component | Use in CrocMonster | Licence |
|---|---|---|
| RustedDuck (TonnEstate) | embedded exact SQL/math engine, capability and state store (Cargo dependency) | proprietary, own repository |
| regex-automata 0.4 | dense DFA for grammar-constrained generation in E1 | MIT OR Apache-2.0 |
| serde_json 1.0 | HTTP API JSON | MIT OR Apache-2.0 |
| llama.cpp / ik_llama.cpp (The ggml authors) | historical reference only, not built or linked; see `research/llama-reference/` | MIT |
| Marmot (Marmot Contributors) | design reference: paged pool, prefix attach, MoE expert grouping | MIT |
| BitNet / T-MAC (Microsoft) | design reference: lookup-table quantized arithmetic | MIT |

The Qwen3.6 model weights are not part of this repository; they are loaded from a separate file under the licence of the
upstream Qwen model card (Apache-2.0 for the Qwen3 family; check the card of the exact file). Optional at run time:
OpenThesaurus synonym sets (LGPL, imported by the operator, not shipped); Wiktionary and Wikipedia content fetched on
demand is CC BY-SA and stored with its source URL.
