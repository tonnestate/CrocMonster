# Third-party notices

| Component | Use in CrocMonster | Licence |
|---|---|---|
| RustedDuck (TonnEstate) | embedded exact SQL/math engine, capability and state store (Cargo dependency) | proprietary, own repository |
| RustedDuck feature `html-crawl` dependencies: reqwest 0.12, url 2, scraper 0.24, robotstxt 0.3, encoding_rs 0.8 | native HTML crawler of the web route (`tools/web.rs::crawl`): robots.txt, fetch, charset, versioned source storage | reqwest/url MIT OR Apache-2.0; scraper ISC; robotstxt Apache-2.0; encoding_rs (Apache-2.0 OR MIT) AND BSD-3-Clause |
| cssparser 0.35, selectors 0.31, dtoa-short 0.3 (Servo, via scraper) | HTML selector parsing inside the crawler; used unmodified as Cargo dependencies | MPL-2.0 (file-level copyleft; no source file of these crates is modified or vendored) |
| Obscura 0.2.5 (installed binary, not linked) | optional rendering of JavaScript pages in the web route (`obscura fetch --dump text`), called as an external process | upstream github.com/h4ckf0r0day/obscura; not shipped, licence per the operator-installed release |
| regex-automata 0.4 | dense DFA for grammar-constrained generation in E1 | MIT OR Apache-2.0 |
| serde_json 1.0 | HTTP API JSON | MIT OR Apache-2.0 |
| lingua 1.8 (pemistahl/lingua-rs) with 8 language models | input language identification (`src/input.rs`) | Apache-2.0 |
| candle-core / candle-nn / candle-transformers 0.11 (Hugging Face) | Marian inference for the fact translation (`src/translate.rs`) | MIT OR Apache-2.0 |
| unicode-normalization 0.1 | NFC of the request text (`src/input.rs`) | MIT OR Apache-2.0 |
| NeMo text processing tables (NVIDIA, commit f884147c) | number, ordinal and fraction words in `data/nemo/`, read by `src/numread.rs` | Apache-2.0 |
| spaCy (explosion/spaCy commit 727aea11) | German and English stop words and tokenizer-exception abbreviations in `data/spacy/`, read by `src/ling.rs` | MIT |
| spacy-lookups-data (commit 180c5da7) | German and English lemma lookup tables in `data/spacy/*-lemma.tsv` | MIT |
| Unicode CLDR (cldr-json commit 7d2b9cb1) | language display names and decimal separators in `data/cldr/` | Unicode-3.0 |
| llama.cpp / ik_llama.cpp (The ggml authors) | historical reference only, not built or linked; see `research/llama-reference/` | MIT |
| Marmot (Marmot Contributors) | design reference: paged pool, prefix attach, MoE expert grouping | MIT |
| BitNet / T-MAC (Microsoft) | design reference: lookup-table quantized arithmetic | MIT |
| XNNPACK (Google and contributors) | design reference: activation-scale reuse and shared activation loads for the E1-A1 Q8_0 two-row Rust kernel; not linked or added as a dependency | [BSD-style](https://github.com/google/XNNPACK/blob/master/LICENSE) |

The Qwen3.6 model weights are not part of this repository; they are loaded from a separate file under the licence of the
upstream Qwen model card (Apache-2.0 for the Qwen3 family; check the card of the exact file). Optional at run time:
the translation model OPUS-MT de-ZH (Helsinki-NLP, Apache-2.0, provisioned by `CROC_MT=DIR ./install.sh`, not shipped);
OpenThesaurus synonym sets (LGPL, imported by the operator, not shipped); Wiktionary and Wikipedia content fetched on
demand is CC BY-SA and stored with its source URL.
