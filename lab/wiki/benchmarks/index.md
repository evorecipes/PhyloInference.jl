# Benchmarks & Profiling

* [CPU Pruning Throughput & Allocation Profile](pruning-performance.md) - Measured single-threaded Julia 1.13.4 performance and allocation results for DNA, AA, and Codon pruning and O(N) gradients.
* [External Tool Validation (IQ-TREE 3, MrBayes, BEAST 2/X, RevBayes)](external-tool-comparison.md) - Head-to-head fixed-tree log-likelihood, ML, and Bayesian posterior comparisons against IQ-TREE 3.1.4, MrBayes 3.2.10, BEAST 2.6.7, and RevBayes 1.4.2.
* [Head-to-Head Speed, ESS/s, and Scaling Benchmarks](speed-and-ess-benchmarks.md) - Single-threaded Apple M5 Max ML runtime, Bayesian ESS/second, and 16-to-256-taxa pruning/gradient scaling benchmarks.
* [West African Ebola 1,610-Genome Benchmark (ebov/space-time)](ebov-1610-benchmark.md) - Real-world 1,610-genome (18,996 bp; 30.6M sites) Ebola phylodynamics benchmark comparing PhyloInference.jl (Native 1t/8t & BEAGLE 1t/8t/GPU) vs BEAST X 10.6.0 and BEAST 2.6.7.
* [Algorithmic Mechanism Ablation Study (Isolated & Combined)](mechanism-ablation-study.md) - Controlled worktree ablation experiments isolating Bactrian/coordinated proposals, collapsed coalescent, locally balanced topology moves, delayed acceptance, NRPT, and CCD/SBN proposals individually and in combination.
* [Adaptive Tree Reconstruction & Likelihood Ablation (R1–R3)](adaptive-reconstruction-ablation.md) - Controlled worktree ablation of Exact Site-Repeat Compression (R1), O(1) Directional 4-Subtree Local Likelihood & Newton ML (R2), and Bit-Packed Sparse Adaptive/Spectral Initializers (R3).
