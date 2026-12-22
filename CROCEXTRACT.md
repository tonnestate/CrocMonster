# CrocExtract — Semantic Kernel Extraction

**Version 1.0** — Companion to ARCHITECTURE.md v1.2 and DEVELOPMENT.md v1.0

## 1. Objective
Use Microsoft BitNet b1.58 2B4T as the initial pretrained reference candidate for CrocCore. Preserve its learned behavior initially while replacing its execution infrastructure with shared Rust and native assembly capabilities. This is semantic extraction, not a line-by-line C++ port or an assertion that learned knowledge can be separated losslessly from weights.

## 2. Upstream assets
- Model: https://huggingface.co/microsoft/bitnet-b1.58-2B-4T
- CPU reference GGUF: https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf
- BF16 master checkpoint for adaptation: https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-bf16
- Reference implementation: https://github.com/microsoft/BitNet
- Model report: https://arxiv.org/abs/2504.12285
- Inference system report: https://arxiv.org/abs/2502.11880
- T-MAC: https://arxiv.org/abs/2407.00088

The official model has approximately 2.4 billion parameters, native ternary linear weights and 8-bit activations. Upstream model and framework advertise MIT licensing; audit exact revisions, dependency licenses, notices and redistribution terms before importing code or assets. Pin source revisions and checkpoint hashes. No weights or upstream code are imported by this document.

## 3. Extraction rather than decompilation
Public C++ source is the primary reference. Compile selected functions with Clang to LLVM IR and target assembly for analysis. Inspect data flow, control flow, layout, arithmetic, vectorization, ABI and memory effects. Use disassembly only where necessary to inspect actual compiled behavior. Compiler IR is not automatically equivalent to a mathematical specification without accounting for undefined behavior, overflow and floating-point semantics.

## 4. Capability mapping
| Upstream capability | Proposed integration |
|---|---|
| Weights, tokenizer and model configuration | CrocCore |
| Ternary dot products and lookup kernels | CrocALU |
| Packed weights and layouts | QICE / ACG |
| BitLinear, attention, RoPE, subln, squared ReLU | CrocIR shared operator contracts |
| KV cache | CrocCache |
| Threading and tiling | CrocScheduler |
| SIMD dispatch | CrocHAL |
| Allocation and lifetime management | Shared Rust infrastructure |

These are provisional responsibilities, not new independent implementations. Audit existing RustedDuck, QICE and other relevant repositories against DEVELOPMENT.md before assigning canonical owners.

## 5. Ternary kernel contract
For weights w_i in {-1,0,+1}, the unscaled dot product equals the sum of activations at positive weights minus the sum at negative weights. Two disjoint bit masks can encode the three states exactly. Preserve upstream packing, activation quantization, scaling, accumulator widths, rounding, saturation and layout semantics at the interface. Two-bit masks are not necessarily the most compact physical encoding. Attention, normalization, embeddings and other operations still require their own arithmetic.

Audit upstream I2_S and TL2 x86 kernels, T-MAC lookup techniques and CPU tiling optimizations before implementing replacements. Establish a scalar reference and SSE2-compatible fallback; optional ISA extensions require CrocHAL checks. Upstream optimized kernels are not assumed to support SSE2-only hardware.

## 6. Toolchain inventory
Clang/LLVM for source-to-IR and assembly analysis; LLVM-MCA for modeled microarchitectural throughput; Alive2 for supported LLVM translation validation; iced-x86 for Rust-based x86 decoding; dynasmrt for optional native emission. Audit versions, licenses and overlap with CrocCompile. These are candidate tools, not mandatory production dependencies. LLVM-MCA estimates are not hardware measurements; Alive2 does not establish arbitrary machine-code equivalence.

## 7. Mandatory reuse-first extraction workflow
Pin upstream revision and checkpoint; establish reference outputs; inventory operator contracts; search Global Capability Registry and internal sources; map each operator to an existing canonical implementation or document the missing capability; lower through CrocIR; validate against the reference; benchmark; replace only accepted paths. Record provenance, exactness, ownership and rollback. Never copy a complete upstream subsystem merely because it is available.

## 8. Validation
Compare tokenizer IDs, packed-weight decoding, quantized activations, per-layer tensors, attention and KV-cache behavior, logits and deterministic generation. Use exact comparisons where contracts permit and declared tolerances for floating-point operations. Include boundary inputs, overflow, tails, alignment, thread counts, long contexts and unsupported ISA fallback. Evaluate German, mathematics, coding and instruction-following quality. Separate exact kernel substitution from approximate model transformation. Retain the original reference outside the final deployment when not required at runtime.

## 9. Native migration and tuning
First establish CPU inference parity with unchanged weights. Then replace validated kernels incrementally with shared Rust/ASM implementations. Use CrocJIT only for validated constrained IR with safe executable-memory policy. Preserve the BF16 master checkpoint separately for CPU adaptation experiments; packed inference weights are not interchangeable with trainable master weights. CPU fine-tuning feasibility, memory and quality remain to be measured. CrocSoup and CrocTune require compatible checkpoints and regression gates.

## 10. Acceptance criteria
No mandatory C++ runtime, GPU or cloud in the target deployment; Windows/Linux x86-64 SSE2 reference path; canonical capability ownership; validated model behavior; measured latency, throughput, RAM, energy and storage; total persistent deployment at most 100 GB decimal. Report conversion and optimization overhead and compare with optimized upstream CPU inference. Do not claim a speedup or equivalent quality before measurement.

## 11. Status
This document specifies the extraction strategy only. Source-level inventory, exact upstream revisions, dependency audit, implementation, CPU tuning and benchmarks remain open. No model assets, code, CI or additional database are introduced. ARCHITECTURE.md and DEVELOPMENT.md remain binding.
