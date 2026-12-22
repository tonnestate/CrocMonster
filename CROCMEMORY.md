# CrocMemory — Memory Traffic, Streaming and Hardware Simulation

**Version 1.0** — Companion to ARCHITECTURE.md v1.5 and DEVELOPMENT.md.

## 1. Objective and ownership
Minimize physical data movement per verified solution while preserving correctness and quality. This specification coordinates existing CrocHAL, CrocScheduler, CrocStream, CrocCache, CrocBounds, CrocIR, CrocCompile and RustedDuck capabilities; it does not introduce another memory engine or database. CPU-only operation, Rust/native assembly, SSE2 fallback and the 100 GB persistent deployment limit remain mandatory. Peak RAM is a separate hardware-specific constraint.

## 2. Roofline and hierarchical traffic model
Use the Roofline bound P <= min(P_peak, B*I), where B is sustained bandwidth and I is operations per transferred byte at the measured hierarchy boundary. Extend to SSD, DRAM, shared/private caches and registers. For each boundary h, account for D_h = D_weights + D_KV + D_activations + D_temporaries + D_metadata + D_other, including reads, writes, write allocation, spills and repeated transfers. Avoid counting the same transfer twice within a boundary; report boundaries separately. An optimistic execution lower bound is max(W/P_peak, max_h D_h/B_h, critical-path latency). Shared resources, dependencies and contention can increase actual time. Define units, operation type and measurement conditions.

## 3. Analytical bandwidth simulator
Inputs: P billion parameters, b bits per weight, active fraction a, effective transfer reduction r, RAM residency hit fraction h, sustained DRAM bandwidth B_ram and SSD bandwidth B_ssd in decimal GB/s.
- Ideal stored weights S=P*b/8 GB.
- Ideal weight bytes requested per token D=S*a*(1-r).
- SSD misses D_ssd=D*(1-h).
- Simplified RAM read time t_ram=D/B_ram; SSD time t_ssd=D_ssd/B_ssd.
- Serial transfer estimate t_ram+t_ssd; optimistic fully overlapped estimate max(t_ram,t_ssd).
- Corresponding transfer-only token rates are reciprocals of these times when positive.

Example: 30B, 4 bits, 10% active, zero additional reduction, 90% byte-weighted RAM hit rate, 25 GB/s RAM and 2 GB/s SSD. S=15 GB, D=1.5 GB, D_ssd=0.15 GB, t_ram=60 ms, t_ssd=75 ms. Serial estimate 135 ms/token (7.41 tokens/s); ideal overlap 75 ms/token (13.33 tokens/s). These are hypothetical transfer-only estimates, not measured inference throughput. SSD staging writes, quantization metadata, shared model weights, KV traffic, CPU computation and latency are omitted. Include staging traffic in calibrated models. Active parameter fraction is not necessarily byte fraction; use actual tensor layouts and access traces. Theoretical ternary density log2(3) is not an actual packed file size. Handle zero traffic without division by zero. No arbitrary transfer reduction is assumed achievable.

## 4. Streaming across the memory hierarchy
SSD holds versioned packed weights and cold experts; RAM holds hot experts and bounded staging buffers; cache-aware tiles feed private/shared caches; native kernels process register-resident blocks. CrocStream handles asynchronous bounded reads, backpressure and cancellation; CrocCache handles residency; CrocScheduler coordinates dependencies and workers; CrocHAL supplies measured topology and bandwidth. Use memory mapping or explicit asynchronous I/O according to measured access patterns and OS support. Avoid assuming memory mapping eliminates physical I/O. Preserve pretrained routing and model semantics. Account for page faults, random access, readahead, NUMA, cache coherence and OS page-cache duplication.

## 5. Double buffering and overlap
For N equal independent blocks with load time L and compute time C, ideal two-stage execution takes L+C+(N-1)*max(L,C), versus N*(L+C) serially. This requires independent resources, sufficient buffering and valid dependencies. Shared DRAM bandwidth, autoregressive dependencies and unpredictable expert routing limit overlap. Measure overlap, wasted prefetch bytes, buffer occupancy and stalls. Bound buffer count and size by available RAM. Prefetch only when useful; cancel stale requests.

## 6. Compute directly on compressed representations
Prefer fused packed-weight kernels that avoid full intermediate materialization. Reuse QICE exact factorization where certified, ACG shared structures, PNP residual/semantic reductions, CrocQuantum spectral transforms, CrocCache XOR/delta formats and RustedDuck columnar operations. XOR encoding alone is not compression; arbitrary arithmetic on XOR deltas is not generally equivalent. Distinguish exact compressed-domain operators from lossy quantization and approximate sparsity. Validate each operator against reference semantics including rounding, overflow, tails and exceptional values. Measure bytes moved including decoding metadata, scratch and output writes. Use raw fallback when compression increases total cost.

## 7. Scientific research inventory
- Roofline: Williams, Waterman, Patterson (2009), https://doi.org/10.1145/1498765.1498785
- LLM in a Flash: https://arxiv.org/abs/2312.11514
- PowerInfer-2: https://arxiv.org/abs/2406.06282
- FlexGen: https://arxiv.org/abs/2303.06865
- FlashAttention: https://arxiv.org/abs/2205.14135
- Cache-Oblivious Algorithms: https://doi.org/10.1109/SFFCS.1999.814600
- Red-Blue Pebble Game: https://doi.org/10.1145/800076.802486
- T-MAC: https://arxiv.org/abs/2407.00088
- PagedAttention: https://arxiv.org/abs/2309.06180

Audit primary literature and implementations. FlashAttention motivates I/O-aware tiling, PagedAttention KV management, T-MAC low-bit kernels, and pebble games communication lower bounds. FlexGen and original PowerInfer-2 accelerator results are not CPU-only performance evidence. Transfer principles, not published accelerator speedups.

## 8. Simulation and measurement toolchain
Use existing tools rather than developing a virtual CPU:
- gem5 (https://www.gem5.org/): processor and memory hierarchy simulation.
- Ramulator 2.0 (https://github.com/CMU-SAFARI/ramulator2): DRAM/controller simulation.
- ChampSim (https://github.com/ChampSim/ChampSim): trace-driven cache/prefetch simulation.
- LLVM-MCA (https://llvm.org/docs/CommandGuide/llvm-mca.html): static instruction throughput and dependencies, not full memory timing.
- STREAM (https://www.cs.virginia.edu/stream/): sustained memory bandwidth benchmark.
- Cachegrind (https://valgrind.org/docs/manual/cg-manual.html): simulated cache behavior.
- llama-roofline (https://github.com/manunicholasjacob/llama-roofline): candidate LLM bandwidth diagnostic; audit MoE support.

Begin with analytical estimates, then actual access traces, calibrated cache/DRAM simulation and real hardware counters. Validate simulator assumptions against measured kernels before extrapolating. Use external tools for research only; no mandatory production dependency. Audit versions, licenses, hardware support and counter availability.

## 9. Adaptive memory policy
PhysalisMe/CrocEvolve searches bounded configurations of tile size, prefetch distance, worker count, cache replacement, expert residency, compression representation, execution order and buffer count. Use existing adaptive policy rather than a duplicate optimizer. Optimize measured end-to-end cost subject to quality, correctness, peak RAM and persistent storage limits. CrocSHAP may attribute performance variation under explicitly defined utility games; attribution does not establish causality. Confirm proposed improvements by controlled ablations. Persist hardware-specific profiles in RustedDuck with versioned invalidation and safe fallback. Stop adding cores when bandwidth saturation or contention worsens performance.

## 10. Memory traffic optimization contract
CrocIR exposes typed dependencies, layout, liveness and estimated traffic per hierarchy boundary. CrocBounds supplies applicable communication bounds; CrocCompile fuses operators, tiles and schedules register use; CrocScheduler chooses measured plans. Compare store/recompute/spill decisions and account for compilation and tuning amortization. Minimize physical traffic subject to correctness and quality, but do not assume minimum bytes always yields minimum latency or energy. Use Pareto tradeoffs and measured execution cost. Exact transformations require equivalence evidence; approximate ones require explicit error contracts and regression tests.

## 11. Benchmark and integration gates
Audit existing kernels and memory infrastructure first. Establish STREAM and storage baselines on target old and modern CPUs, then trace reference BitNet and Qwen candidate workloads. Compare resident versus streamed weights, sequential versus overlapped execution, raw versus packed/fused kernels, fixed versus adaptive scheduling, and dense versus MoE access patterns. Separate prefill and decode, cold and warm cache, single request and batching. Measure tokens/s, time to first token, verified solutions/s, bytes/token per boundary, effective bandwidth, cache misses, page faults, prefetch waste, peak RAM, CPU cycles and energy where measurable. Report quality, variance, failed attempts and all overhead. Validate under limited RAM, slow storage, random routing and bandwidth saturation. Use identical checkpoints and task semantics for runtime comparisons.

## 12. Status
Architecture and analytical model only. No cycle-accurate simulation, source audit, hardware measurements or speedup claims have been established. Actual bandwidth, target hardware, expert access traces and native compressed-domain operator coverage remain open. No new code, CI, database or mandatory accelerator is introduced.
