
# Benchmark 0: GPU Sparse Solver Benchmark (cuDSS batched vs manual)

This document explains the benchmark script in this folder and serves as a small template you can copy for your own experiments.

## TL;DR
We compare three ways to solve many sparse linear systems on the GPU using **cuDSS**:
1) **`CudssBatchedSolver`** over a vector of CSR matrices with batched dense RHS/solution.
2) **Manual per-system**: construct a fresh `CudssSolver` for each system and run `analysis → factorization → solve`.
3) **Manual with refactorization**: do full `analysis/factorization` once, then for subsequent systems call `refactorization → solve` (reusing the same solver handle), which is faster when sparsity patterns are similar.

Results are timed with `BenchmarkTools.@belapsed` over increasing batch sizes (powers of two), and a log–log plot is saved as `diffopt_batch.png`.

---

## How to run (Slurm)
```bash
# on slurm:
module load julia
module load cuda
julia --project -e 'include("run_linear_solve_benchmark.jl")'
```
Where `run_linear_solve_benchmark.jl` contains the snippet in this folder.

---

## What the script does

### 1) Load data
```julia
using JLD2
@load "diffopt_ik_batch.jld2" Ms Ns
```
- `Ms`: a list of LHS matrices (CPU, typically `SparseMatrixCSC`).
- `Ns`: the corresponding RHS (dense vectors or matrices).

### 2) Keep types consistent
To avoid host↔device type mismatches, we coerce everything to a single floating type (here `Float32`) on the **CPU** first.
Key choices:
- `T = Float32`, integer index `Ti = Cint`.
- Convert `Ms` to `SparseMatrixCSC{T, Int}` and `Ns` to dense `Array{T}`.

### 3) Build GPU data structures (gotchas)
- **Always** construct GPU **CSR** directly from CPU CSC:  
  `CuSparseMatrixCSR{T}(A::SparseMatrixCSC)`  
  Do **not** call `cu(A)` on a CSC matrix (that yields GPU CSC and later CSR conversion can fail or be slow).
- RHS/solution are dense `CuMatrix{T}` (vector RHS reshaped to `n×1`).

### 4) Prepare batches
`prepare(batch)` returns:
- `A_vec :: Vector{CuSparseMatrixCSR{T,Ti}}` — one CSR per system.
- `B_vec, X_vec :: Vector{CuMatrix{T}}` — dense RHS/solution per system.
- `A_bm, B_bm, X_bm :: CudssBatchedMatrix` — batched *views* for dense arrays.

### 5) Three solver modes
- **Batched (`cudssbatch`)**: construct `CudssBatchedSolver(A_vec, fac, view)` **from the vector of CSR matrices**, then call the three phases:
  `analysis → factorization → solve`.
- **Manual (`manualbatch`)**: loop over systems; for each `A[i]`, create a fresh `CudssSolver` and run the three phases.
- **Manual + refactorization (`manualrfbatch`)**: do one full solve; for the rest:
  `cudss_set(solver, A[i]) → refactorization → solve` (reuses structure/handles).

> cuDSS phases
> - **analysis**: symbolic setup (inspector).  
> - **factorization**: numeric factorization of the current matrix.  
> - **solve**: triangular solves with the factors.  
> - **refactorization**: update factors for a new numeric matrix with *similar structure*.

### 6) Benchmark sweep
Batch sizes: `2^1 … 2^8`. For each size:
- Time each mode using `@belapsed` (returns seconds).
- Push timings into arrays and print human-readable ms.
- Plot all curves with log–log axes and save `diffopt_batch.png`.

---

## Result Plannar Arm example

Inverse Kinematics (IK) computes joint angles that place a robot’s end-effector at a desired target $(x_t,y_t)$. For a 2-link planar arm with joint angles $\theta_1,\theta_2$, the end-effector position is:
```math
f(\theta_1,\theta_2) = \bigl(\ell_1\cos(\theta_1) + \ell_2\cos(\theta_1+\theta_2),\,\,
\ell_1\sin(\theta_1) + \ell_2\sin(\theta_1+\theta_2)\bigr).
```
We can solve an NLP:
```math
\min_{\theta_1,\theta_2} \;\; (\theta_1^2 + \theta_2^2),
\quad\text{s.t.}\quad f(\theta_1,\theta_2) = (x_t,y_t).
```
$(x_t,y_t)$ are the parameters. 

Comparing the three modes, we see that for small batches the overhead of `CudssBatchedSolver` is larger then Manual with refactorization, but as batch size increases, it becomes much more efficient than the manual approaches. The manual with refactorization is faster than the full manual solve for batches with size withing the range analyzed ($< 2^8$) but still lags behind the batched solver for larger batches. Moreover, it seems that the manual + refactorization approach scales worse than linearly with batch size, while the Manual full solve scales roughly linearly.

![benchmark_0_diffopt_ik_batch](./benchmark_0_diffopt_ik_batch.png)

## AC-OPF example
We also benchmark the three modes on a batch of AC Optimal Power Flow (AC-OPF) problems from the PGLib-OPF library. Interestingly we see that now the manual with refactorization approach is faster than the batched solver for all batch sizes, while the manual full solve is still the slowest. 

![benchmark_0_ac_dataset_pglib_opf_case300_ieee](./benchmark_0_ac_dataset_pglib_opf_case300_ieee.png)