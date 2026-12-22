# CrocAtlas — Geometric Knowledge Representation

**Version 1.0** — Research specification complementing CROCMOA.md, CROCGRAPH.md, CROCMEMORY.md and CROCSELECT.md.

## 1. Objective and ownership
Investigate coordinate-based knowledge representations for efficient addressing, neighborhood search and task-conditioned retrieval. CrocAtlas is a functional contract over RustedDuck, CrocSymbol, CrocGraph, CogC, QICE and CrocSelect, not another database or execution engine. Maintain CPU-native Rust/assembly, SSE2 fallback and the 100 GB persistent deployment budget.

## 2. Geodetic inspiration
WGS84 is a geodetic reference system, not a semantic embedding algorithm. Borrow the principles of explicit coordinate reference systems, hierarchical spatial addressing, distance metrics, regional indexing and coordinate transformations. Define a versioned knowledge coordinate system with dimension, domain, metric, precision and mapping provenance. Do not assume geographic coordinates themselves encode knowledge.

## 3. Spatial representation and indexing
Audit existing implementations of Geohash, H3, S2 Geometry, Hilbert curves, Morton/Z-order codes, R-trees, KD-trees, quadtrees, octrees and Voronoi partitions. H3 and S2 partition spherical geography; transfer their hierarchical principles only where geometry permits. Morton codes interleave coordinate bits and are candidates for shared Rust/assembly kernels. Hilbert and Morton order preserve locality imperfectly; nearby points need not have nearby codes. Compare index construction, updates, dimensionality and query costs.

## 4. Mathematical knowledge spaces
Represent eligible knowledge objects by versioned coordinates z=f(object), with an explicitly defined metric or similarity function. Investigate Euclidean, spherical, hyperbolic, discrete Hamming and product spaces. Separate exact algebraic coordinates from learned semantic embeddings. Record distortion, uncertainty and out-of-distribution behavior. No assumption that arbitrary knowledge graphs admit faithful low-dimensional embeddings.

## 5. Hierarchical atlas and symbolic addresses
Use coarse regions, finer cells and stable object identifiers to address knowledge at multiple resolutions. CrocSymbol may reference region identifiers and typed objects; coordinates do not replace exact identity or provenance. Investigate quantized coordinates, Morton prefixes, shared dictionaries and compact posting lists. Support multiple task-specific maps referencing the same canonical objects without duplicating authoritative data. Account for all index and mapping storage.

## 6. Cognitive map research
Investigate self-organizing maps, grid-cell and place-cell research, cognitive maps, successor representations, Poincare embeddings, hyperbolic neural networks and vector symbolic architectures. Distinguish biological observations, computational models and engineering hypotheses. Learned geometric organization is not evidence of human-like cognition. PhysalisMe may optimize bounded mapping objectives using independent validation.

## 7. Graph and algebraic integration
CrocGraph retains explicit typed relationships and evidence provenance; CrocAtlas supplies candidate neighborhoods. QICE investigates applicable coordinate transforms and structured factorization; ACG shares canonical structures. PNP/Lighthouse reductions require their actual mathematical hypotheses. Spatial proximity alone cannot establish equivalence, causality, proof dependencies or safe elimination. Preserve graph edges that cross distant regions.

## 8. Task-conditioned retrieval and attention
Map a task to one or more query regions with uncertainty. Use bounded spatial queries to generate candidates, then graph traversal, personalized PageRank, exact lookup or semantic scoring as appropriate. CogC enforces mandatory information and fidelity constraints; CrocAttention may use candidates only under its numerical and quality contracts. CrocSelect compares retrieval overhead with direct lookup. Provide fallback for rare concepts, distant dependencies and ambiguous queries.

## 9. Scientific reference inventory
Primary-source and implementation audit required:
- Kohonen, Self-Organized Formation of Topologically Correct Feature Maps (1982), https://doi.org/10.1007/BF00337288
- Hafting et al., Microstructure of a Spatial Map in the Entorhinal Cortex (2005), https://doi.org/10.1038/nature03721
- Constantinescu et al., Organizing Conceptual Knowledge in Humans with a Gridlike Code (2016), https://doi.org/10.1126/science.aaf0941
- Stachenfeld et al., The Hippocampus as a Predictive Map (2017), https://doi.org/10.1038/nn.4650
- Nickel and Kiela, Poincare Embeddings for Learning Hierarchical Representations (2017), https://arxiv.org/abs/1705.08039
- Ganea et al., Hyperbolic Neural Networks (2018), https://arxiv.org/abs/1805.09112
- Guttman, R-Trees: A Dynamic Index Structure for Spatial Searching (1984), https://doi.org/10.1145/602259.602266
- H3 reference: https://h3geo.org/
- S2 Geometry reference: https://s2geometry.io/
These are research leads, not verified compatibility or novelty claims.

## 10. Native execution and reuse-first audit
Inventory RustedDuck spatial indexes, bit interleaving, distance kernels, graph operations and existing FruitStack geographic code before adding capabilities. Reuse shared CrocHAL/CrocALU kernels and canonical capability registry. Optional ISA acceleration requires portable SSE2/scalar fallback. Avoid mandatory external geospatial runtimes, duplicate indexes with identical contracts or a new persistence engine.

## 11. Benchmark and validation
Compare exact lookup, brute-force similarity, graph retrieval, spatial indexing and combined policies under matched task and hardware budgets. Measure neighborhood recall, distortion, task success, mandatory evidence retention, index construction/update time, query latency, physical bytes, peak RAM and amortization. Test high-dimensional data, boundary effects, skew, disconnected knowledge, changing embeddings and long-range dependencies. Count mapping and maintenance overhead. Require demonstrated end-to-end benefit before promotion.

## 12. Status and hypothesis
The hypothesis is that hierarchical geometric addressing combined with symbolic and graph representations can reduce candidate retrieval and physical data movement while preserving required knowledge fidelity. WGS84 is inspiration, not a proposed semantic coordinate standard. Existing implementation coverage, coordinate mappings, primary-source audits and comparative CPU benchmarks remain open. No new code, database or CI. Research phase remains open.
