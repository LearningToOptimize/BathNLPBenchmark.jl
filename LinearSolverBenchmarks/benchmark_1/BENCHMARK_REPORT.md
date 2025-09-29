# Benchmark 1 — Precision: cuDSS batched vs manual

## Objective
Evaluate numerical precision of cuDSS sparse linear solves on GPU when invoked via:
- CudssBatchedSolver (batched API)
- Manual loop of CudssSolver per system
- Manual refactorization (reuse one solver with refactorization across systems)

Metric: absolute residual magnitude |A·X − B| (average and maximum), aggregated across a batch.

## Dataset
AC power flow matrix set: pglib_opf_case300_ieee. RHS shapes include both vectors and tall dense matrices. Values are coerced to Float32 before moving to GPU.

## Method (summary)
- Build CuSparseMatrixCSR for each CPU CSC matrix and dense CuArray RHS.
- For each batch size (powers of two), solve all systems using the three methods above.
- Compute residuals on GPU, transfer to CPU, and reduce in Float64 to avoid FP32 reduction artifacts; aggregate per batch.

## Results
Average and maximum absolute residuals versus batch size:

![Average absolute error](./abs_benchmark_1_ac_dataset_pglib_opf_case300_ieee_residuals.png)

![Maximum absolute error](./abs_benchmark_1_ac_dataset_pglib_opf_case300_ieee_max_residuals.png)

## Key findings
- The batched cuDSS path (CudssBatchedSolver) exhibits residuals that are many orders of magnitude larger (≈1e12–1e18) than both manual approaches across all tested batch sizes.
- Manual loop and manual refactorization produce small residuals that stay close to each other across batch sizes; refactorization shows slightly higher worst‑case residuals at larger batches but remains bounded compared to batched.
- CPU LU solves (computed for reference in the script) align with the manual GPU paths; the discrepancy is isolated to the cuDSS batched mode.

## Interpretation
The precision gap points to a likely issue specific to the batched invocation (e.g., argument layout/strides of batched dense RHS/solution, matrix format/view flags, or a library bug). The individual (non‑batched) cuDSS solves do not display the problem on the same data.

## Next steps
- Double‑check batched container construction: ensure CSR matrices and dense RHS/solution have correct leading dimensions and view flags.
- Re‑run with smaller synthetic systems to isolate the minimal failing case and compare against a CPU baseline.
- Try FP64 and verify whether the gap persists or reduces; record timing and precision trade‑offs.
- Validate whether all batched matrices share or differ in sparsity pattern and whether this impacts the batched API.
- Test newer cuDSS/CUDA driver versions to rule out a library issue.

## Reproduce
From the repository root:

```bash
julia --project -e 'include("LinearSolverBenchmarks/benchmark_1/precision_benchmark.jl")'
```

The script will save the figures into this folder and print per‑method residual summaries.
