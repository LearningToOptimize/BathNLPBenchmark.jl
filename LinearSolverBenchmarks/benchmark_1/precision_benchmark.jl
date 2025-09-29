# on slurm:
# module load julia
# module load cuda

# nsys profile --stats=true --force-overwrite=true -o julia --project run_linear_solve_benchmark.jl

# GPU sparse solver
using CUDA, CUDA.CUSPARSE, CUDSS
using BenchmarkTools, LinearAlgebra, SparseArrays, Statistics, JLD2, Plots

case_name = "ac_dataset_pglib_opf_case300_ieee"
# case_name = "diffopt_ik_batch"
file = joinpath(dirname(dirname(@__DIR__)), "data", case_name * ".jld2")
# when manually testing:
file = joinpath(pwd(), "data", case_name * ".jld2")

@load file Ms Ns

# ---- Data prep ----
const FP_TYPE = Float64
const INT_TYPE = Cint
num_ir = 100

# Keep original CPU types; conversion happens in GPU transfer helpers

# ---- Helpers ----
"""
    to_cu_csr(A::SparseMatrixCSC, T=eltype(A))

Construct GPU CSR directly from the CPU sparse matrix. Avoid cu(A) -> GPU CSC.
"""
to_cu_csr(A::SparseMatrixCSC, T=eltype(A)) = CUDA.CUSPARSE.CuSparseMatrixCSR{T}(A)

# Dense RHS on GPU (handles vector or matrix)
function to_cu_rhs(B, T=eltype(B))::CuMatrix{T}
    if isa(B, AbstractVector)
        m = size(B, 1)
        return reshape(cu(T.(B)), m, 1)
    elseif isa(B, AbstractMatrix)
        return cu(convert(Matrix{T}, B))
    else
        error("Unsupported RHS type: $(typeof(B))")
    end
end

# Prepare both batched containers and raw vectors for manual loops
function prepare_batch(Ms, Ns, batch_size::Integer, T=FP_TYPE, Ti=INT_TYPE)
    A_vec = Vector{CUDA.CUSPARSE.CuSparseMatrixCSR{T,Ti}}(undef, batch_size)   # LHS (sparse CSR)
    X_vec = Vector{CuMatrix{T}}(undef, batch_size)               # solution (dense)
    B_vec = Vector{CuMatrix{T}}(undef, batch_size)               # RHS (dense)

    for i in 1:batch_size
        A = to_cu_csr(Ms[i], T)           # CuSparseMatrixCSR{T,Ti}
        n = size(A, 1)
        B = to_cu_rhs(Ns[i], T)           # CuMatrix{T}
        X = CUDA.zeros(T, n, size(B, 2))  # CuMatrix{T}
        A_vec[i] = A
        B_vec[i] = B
        X_vec[i] = X
    end

    # Only the sparse batch takes structure/view; dense batches need no extra args
    A_bm = CudssBatchedMatrix(A_vec, "G", 'F')
    X_bm = CudssBatchedMatrix(X_vec)
    B_bm = CudssBatchedMatrix(B_vec)

    return (A_bm, X_bm, B_bm, A_vec, X_vec, B_vec)
end

# ---- cuDSS runners ----
# Build the solver from the VECTOR OF CSR MATRICES (A_vec), not the batched container.
function cudssbatch(A_vec, X_bm, B_bm; fac="G", view='F') 
    CUDA.@sync begin
        batchsolver = CudssBatchedSolver(A_vec, fac, view)
        CUDSS.cudss_set(batchsolver, "ir_n_steps", num_ir)
        cudss("analysis",       batchsolver, X_bm, B_bm)
        cudss("factorization",  batchsolver, X_bm, B_bm)
        cudss("solve",          batchsolver, X_bm, B_bm)
    end
end

function manualbatch(A_vec, X_vec, B_vec; fac="G", view='F') 
    CUDA.@sync for i in eachindex(A_vec)
        solver = CudssSolver(A_vec[i], fac, view)
        CUDSS.cudss_set(solver, "ir_n_steps", num_ir)
        cudss("analysis",       solver, X_vec[i], B_vec[i])
        cudss("factorization",  solver, X_vec[i], B_vec[i])
        cudss("solve",          solver, X_vec[i], B_vec[i])
    end
end

function manualrfbatch(A_vec, X_vec, B_vec; fac="G", view='F')
    CUDA.@sync begin
        solver = CudssSolver(A_vec[1], fac, view)
        CUDSS.cudss_set(solver, "ir_n_steps", num_ir)
        cudss("analysis",       solver, X_vec[1], B_vec[1])
        cudss("factorization",  solver, X_vec[1], B_vec[1])
        cudss("solve",          solver, X_vec[1], B_vec[1])
        for i in 2:length(A_vec)
            cudss_set(solver, A_vec[i])
            cudss("refactorization", solver, X_vec[i], B_vec[i])
            cudss("solve",           solver, X_vec[i], B_vec[i])
        end
    end
end

# ---- Precision analysis: average absolute error |AX - B| per method and batch size ----

# Compute per-system average and max absolute error in a numerically-stable way
# We form the residual on GPU, then copy to CPU and reduce in Float64 to avoid
# GPU reduction edge cases (e.g., CUBLAS nrm2 issues / overflow in Float32 sums).

batchsizes = [2^i for i in 1:2]
res_batched_mean  = Float64[]
res_manual_mean   = Float64[]
res_manualrf_mean = Float64[]
res_batched_max   = Float64[]
res_manual_max    = Float64[]
res_manualrf_max  = Float64[]
res_cpu_mean     = Float64[]
res_cpu_max      = Float64[]

tol = 1e-5
for batch in batchsizes
    println("Batch size: $batch")
    # Prepare inputs
    A_bm, X_bm_pre, B_bm, A_vec, X_vec_pre, B_vec = prepare_batch(Ms, Ns, batch, FP_TYPE, INT_TYPE)

    # Allocate separate X buffers per method to avoid interference
    X_vec_batched = [CUDA.zeros(FP_TYPE, size(B_vec[i], 1), size(B_vec[i], 2)) for i in 1:batch]
    X_bm          = CudssBatchedMatrix(X_vec_batched)

    X_vec_manual  = [CUDA.zeros(FP_TYPE, size(B_vec[i], 1), size(B_vec[i], 2)) for i in 1:batch]
    X_vec_rf      = [CUDA.zeros(FP_TYPE, size(B_vec[i], 1), size(B_vec[i], 2)) for i in 1:batch]

    # Run solves
    cudssbatch(A_vec, X_bm, B_bm; fac="G", view='F')
    manualbatch(A_vec, X_vec_manual, B_vec; fac="G", view='F')
    manualrfbatch(A_vec, X_vec_rf, B_vec; fac="G", view='F')

    res_cpu_mean_ = zeros(Float64, batch)
    res_cpu_max_  = zeros(Float64, batch)
    batched_means = zeros(FP_TYPE, batch)
    batched_maxes = zeros(FP_TYPE, batch)
    manual_means  = zeros(FP_TYPE, batch)
    manual_maxes  = zeros(FP_TYPE, batch)
    rf_means      = zeros(FP_TYPE, batch)
    rf_maxes      = zeros(FP_TYPE, batch)
    for i in 1:batch
        # A_cpu = lu(Ms[i]) # needs the corrected dataset
        # B_cpu = Ns[i]
        # X_cpu = zeros(size(Ms[i], 1), size(Ns[i], 2))
        # ldiv!(X_cpu, A_cpu, B_cpu)
        # # cpu residual
        # aux = abs.(Ms[i] * X_cpu .- B_cpu)
        # res_cpu_mean_[i] = mean(aux)
        # res_cpu_max_[i]  = maximum(aux)
        # batched residual
        aux = abs.(Ms[i] * Array(X_vec_batched[i]) .- Ns[i])
        batched_means[i] = mean(aux)
        batched_maxes[i] = maximum(aux)
        # manual residual
        aux = abs.(Ms[i] * Array(X_vec_manual[i]) .- Ns[i])
        manual_means[i]  = mean(aux)
        manual_maxes[i]  = maximum(aux)
        # manual rf residual
        aux = abs.(Ms[i] * Array(X_vec_rf[i]) .- Ns[i])
        rf_means[i]      = mean(aux)
        rf_maxes[i]      = maximum(aux)
    end
    # push!(res_cpu_mean, mean(res_cpu_mean_))
    # push!(res_cpu_max,  maximum(res_cpu_max_))
    # println("  CPU (Julia) avg|AX-B|: mean=$(mean(res_cpu_mean_)) max=$(maximum(res_cpu_max_))")


    push!(res_batched_mean, mean(batched_means))
    push!(res_manual_mean,  mean(manual_means))
    push!(res_manualrf_mean, mean(rf_means))
    push!(res_batched_max,  maximum(batched_maxes))
    push!(res_manual_max,   maximum(manual_maxes))
    push!(res_manualrf_max, maximum(rf_maxes))

    println("  CudssBatchedSolver avg|AX-B|: mean=$(mean(batched_means)) max=$(maximum(batched_maxes))")
    println("  Manual batch avg|AX-B|:       mean=$(mean(manual_means))  max=$(maximum(manual_maxes))")
    println("  Manual refactor avg|AX-B|:    mean=$(mean(rf_means))      max=$(maximum(rf_maxes))")
end

# ---- Plot ----
num_batches = length(batchsizes)
# Average absolute error vs batch size
plot(batchsizes, res_batched_mean[1:num_batches];  yscale=:log10, label="CudssBatchedSolver",
     xscale=:log2, xlabel="Batch size", ylabel="Avg |AX-B|",
     legend=:topleft)
plot!(batchsizes, res_manual_mean[1:num_batches];     label="Manual batch")
plot!(batchsizes, res_manualrf_mean[1:num_batches];   label="Manual refactorization",
      title="Average absolute error: cuDSS batched vs manual")
savefig("benchmark_1_" * case_name * "_residuals.png")
println("Saved figure to benchmark_1_" * case_name * "_residuals.png")
# Maximum absolute error vs batch size
plot(batchsizes, res_batched_max[1:num_batches];  yscale=:log10,   label="CudssBatchedSolver",
     xscale=:log2, xlabel="Batch size", ylabel="Max |AX-B|",
     legend=:topleft)
plot!(batchsizes, res_manual_max[1:num_batches];     label="Manual batch")
plot!(batchsizes, res_manualrf_max[1:num_batches];   label="Manual refactorization",
      title="Maximum absolute error: cuDSS batched vs manual")
savefig("benchmark_1_" * case_name * "_max_residuals.png")
println("Saved figure to benchmark_1_" * case_name * "_max_residuals.png")
