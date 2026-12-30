# Third-party notices

| Component | Use in CrocMonster | Licence |
|---|---|---|
| RustedDuck (TonnEstate) | embedded exact SQL/math engine, capability and state store (Cargo dependency) | proprietary, own repository |
| regex-automata 0.4 | dense DFA for grammar-constrained generation in E1 | MIT OR Apache-2.0 |
| serde_json 1.0 | HTTP API JSON | MIT OR Apache-2.0 |
| fasttext 0.8 (messense/fasttext-rs) | native Rust inference of the language identification model (`src/input.rs`) | MIT |
| unicode-normalization 0.1 | NFC of the request text (`src/input.rs`) | MIT OR Apache-2.0 |
| NeMo text processing tables (NVIDIA, commit f884147c) | number, ordinal and fraction words in `data/nemo/`, read by `src/numread.rs` | Apache-2.0 |
| Unicode CLDR (cldr-json commit 7d2b9cb1) | language display names and decimal separators in `data/cldr/` | Unicode-3.0 |
| llama.cpp / ik_llama.cpp (The ggml authors) | historical reference only, not built or linked; see `research/llama-reference/` | MIT |
| Marmot (Marmot Contributors) | design reference: paged pool, prefix attach, MoE expert grouping | MIT |
| BitNet / T-MAC (Microsoft) | design reference: lookup-table quantized arithmetic | MIT |

The Qwen3.6 model weights are not part of this repository; they are loaded from a separate file under the licence of the
upstream Qwen model card (Apache-2.0 for the Qwen3 family; check the card of the exact file). Optional at run time:
the fastText language identification model `lid.176.bin` (Facebook, CC BY-SA 3.0, provisioned by `CROC_LID=FILE ./install.sh`
into DATA/models, not shipped; without it the input language is "und" and the configured default output language applies);
OpenThesaurus synonym sets (LGPL, imported by the operator, not shipped); Wiktionary and Wikipedia content fetched on
demand is CC BY-SA and stored with its source URL.
