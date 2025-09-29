# on slurm:
# module load julia
# module load cuda

# nsys profile --stats=true --force-overwrite=true -o julia --project run_linear_solve_benchmark.jl

using ArgParse

# Profiled GPU sparse solver
using CUDA, CUDA.CUSPARSE, CUDSS, NVTX
using BenchmarkTools, LinearAlgebra, SparseArrays, Statistics, JLD2, Plots

const INT_TYPE = Cint
const FP_TYPE = Float64

# ---- Helpers ----
# IMPORTANT: construct GPU CSR directly from the CPU sparse matrix.
# Do NOT call cu(A) here; it would give GPU CSC and then fail converting to CSR.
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

"""
    prepare_batch(Ms, Ns, batch_size::Integer, T=FP_TYPE, Ti=INT_TYPE)

# Arguments
- `Ms`: Vector of sparse matrices (CPU)
- `Ns`: Vector of RHS (CPU)
- `batch_size`: Number of systems to prepare
- `T`: Floating point type (default FP_TYPE)
- `Ti`: Integer type (default INT_TYPE)
"""
function prepare_batch(Ms, Ns, batch_size::Integer, T=FP_TYPE, Ti=INT_TYPE)
    A_vec = Vector{CUDA.CUSPARSE.CuSparseMatrixCSR{T,Ti}}(undef, batch_size)   # LHS (sparse CSR)
    X_vec = Vector{CuMatrix{T}}(undef, batch_size)               # solution (dense)
    B_vec = Vector{CuMatrix{T}}(undef, batch_size)               # RHS (dense)

    for i in 1:batch_size
        A = to_cu_csr(Ms[i], T)           # CuSparseMatrixCSR{T,Ti}
        n = size(A, 1)
        B = to_cu_rhs(Vector{T}(Ns[i][:, 1]), T)   # CuMatrix{T}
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

function prepare_batch_uniform(Ms, Ns, batch_size::Integer, T=FP_TYPE)
    A = to_cu_csr(Ms[1], T)  # CuSparseMatrixCSR{T,Ti}
    n = size(A, 1)
    rowPtr = A.rowPtr
    colVal = A.colVal

    # Pre-allocate memory
    nzVal = reduce(vcat, to_cu_csr(Ms[i], T).nzVal for i in 1:batch_size)  # LHS non-zero coeffs

    # RHS data
    B = CudssMatrix(T, n; nbatch=batch_size)
    Bdat = CuVector{T}(reduce(vcat, Ns[i][:, 1] for i in 1:batch_size))  # RHS coeffs
    cudss_set(B, Bdat)

    # Solution working memory
    X = CudssMatrix(T, n; nbatch=batch_size)
    Xdat = CUDA.zeros(T, n * batch_size)  # working memory for solution
    cudss_set(X, Xdat)

    return rowPtr, colVal, nzVal, X, Xdat, B, Bdat
end

# ---- cuDSS runners ----
# Build the solver from the VECTOR OF CSR MATRICES (A_vec), not the batched container.
function cudssbatch(A_vec, X_bm, B_bm; fac="G", view='F')
    CUDA.@sync begin
        NVTX.@range "cudssbatch making solver" begin
            batchsolver = CudssBatchedSolver(A_vec, fac, view)
        end
        NVTX.@range "cudssbatch analysis" begin
            cudss("analysis",       batchsolver, X_bm, B_bm)
        end
        NVTX.@range "cudssbatch factorization" begin
            cudss("factorization",  batchsolver, X_bm, B_bm)
        end
        NVTX.@range "cudssbatch solve" begin
            cudss("solve",          batchsolver, X_bm, B_bm)
        end
    end
end

"""
    cudssbatch_uniform(rowPtr, colVal, nzVal, X, B; fac="G", view='F', ubatch_index=-1)

Uniform batched linear system solve. Assumes all LHS matrices have the same sparsity pattern.

# Arguments
- `rowPtr`: Common row pointer (CuVector{Cint})
- `colVal`: Common column indices (CuVector{Cint})
- `nzVal`: Non-zero values of all matrices, concatenated (CuVector{T})
- `X`: Batched solution (CudssMatrix)
- `B`: Batched RHS (CudssMatrix)
- `fac::String`: Factorization type (default "G" for GPU LU)
- `view::Char`: Storage view, use 'F' to pass the full matrix
- `ubatch_index::Integer`: Keep this value at `-1` to factorize and solve all matrices in the batch.

!!! warning
    `X` and `B` are `CudssMatrix` structs obtained from `prepare_batch_uniform`.
    To access the underlying data, use the `Xdat` and `Bdat` returned by `prepare_batch_uniform`.
"""
function cudssbatch_uniform(rowPtr, colVal, nzVal, X, Xdat, B, Bdat; fac="G", view='F', ubatch_index=-1)
    m, r = divrem(length(nzVal), length(colVal))
    r == 0 || error("nzVal length is not a multiple of colVal length")

    CUDA.@sync begin
        NVTX.@range "CUDSS ubatch making solver" begin
            batchsolver = CudssSolver(rowPtr, colVal, nzVal, fac, view)
            cudss_set(batchsolver, "ubatch_size", m)
            cudss_set(batchsolver, "ubatch_index", ubatch_index)
        end
        NVTX.@range "CUDSS ubatch analysis" begin
            cudss("analysis",       batchsolver, X, B)
        end
        NVTX.@range "CUDSS ubatch factorization" begin
            cudss("factorization",  batchsolver, X, B)
        end
        NVTX.@range "CUDSS ubatch solve" begin
            cudss("solve",          batchsolver, X, B)
        end
    end
    return nothing
end


function manualbatch(A_vec, X_vec, B_vec; fac="G", view='F')
    CUDA.@sync for i in eachindex(A_vec)
        solver = CudssSolver(A_vec[i], fac, view)
        NVTX.@range "manualbatch analysis" begin
            cudss("analysis",       solver, X_vec[i], B_vec[i])
        end
        NVTX.@range "manualbatch factorization" begin
            cudss("factorization",  solver, X_vec[i], B_vec[i])
        end
        NVTX.@range "manualbatch solve" begin
            cudss("solve",          solver, X_vec[i], B_vec[i])
        end
    end
end

function manualrfbatch(A_vec, X_vec, B_vec; fac="G", view='F')
    CUDA.@sync begin
        solver = CudssSolver(A_vec[1], fac, view)
        NVTX.@range "manualrfbatch analysis" begin
            cudss("analysis",       solver, X_vec[1], B_vec[1])
        end
        NVTX.@range "manualrfbatch factorization" begin
            cudss("factorization",  solver, X_vec[1], B_vec[1])
        end
        NVTX.@range "manualrfbatch solve" begin
            cudss("solve",          solver, X_vec[1], B_vec[1])
        end
        for i in 2:length(A_vec)
            cudss_set(solver, A_vec[i])
            NVTX.@range "manualrfbatch refactorization" begin
                cudss("refactorization", solver, X_vec[i], B_vec[i])
            end
            NVTX.@range "manualrfbatch solve" begin
                cudss("solve",           solver, X_vec[i], B_vec[i])
            end
        end
    end
end


function parse_commandline()
    s = ArgParseSettings()

    @add_arg_table! s begin
        "--dataset"
            help = "Path to linear system dataset, stored as a JLD2 file"
            arg_type = String
        "--precision"
            help = "Numerical precision. Either single/32/Float32 or double/64/Float64"
            arg_type = String
            default = "double"
        "--nvtx"
            help = "Enable NVTX profiling"
            action = :store_true
    end

    return parse_args(s)
end

function main()
    # Parse CL args
    parsed_args = parse_commandline()

    # Load dataset
    precision = lowercase(parsed_args["precision"])
    T = if precision in ("single", "32", "float32")
        Float32
    elseif precision in ("double", "64", "float64")
        Float64
    else
        println("Error: unsupported precision: $(parsed_args["precision"]). Supported: Float32, Float64")
        exit(0)
    end

    # Grab data and perform a pre-compilation run before the real deal
    @info "Loading and preparing data"
    if !isfile(parsed_args["dataset"])
        println("Error: dataset file not found: $(parsed_args["dataset"])")
        exit(0)
    end
    Ms, Ns = JLD2.load(parsed_args["dataset"], "Ms", "Ns")

    @info "Pre-compilation run (single execution, batch size of 2)"
    A_bm, X_bm, B_bm, A_vec, X_vec, B_vec = prepare_batch(Ms, Ns, 2, T, Cint)
    rowPtr, colVal, nzVal, X, Xdat, B, Bdat = prepare_batch_uniform(Ms, Ns, 2, T)
    NVTX.@range "Pre-compile run" begin
        cudssbatch(A_vec, X_bm, B_bm; fac="G", view='F')
        cudssbatch_uniform(rowPtr, colVal, nzVal, X, B; fac="G", view='F')
        manualbatch(A_vec, X_vec, B_vec; fac="G", view='F')
        manualrfbatch(A_vec, X_vec, B_vec; fac="G", view='F')
    end

    # Do we want profiling or benchmarking?
    NVTX_JULIA_PROFILE = parsed_args["nvtx"]
    batch_sizes = [2^i for i in 0:6]  # 1 -- 64
    if NVTX_JULIA_PROFILE
        main_profile(Ms, Ns; batch_sizes, T)
    else
        main_benchmark(Ms, Ns; batch_sizes, T)
    end
    return nothing
end

"""
    main_profile(Ms, Ns; batch_sizes, T)

Execute each function once, per batch size, for NVTX profiling.

# Arguments
- `Ms`: Vector of sparse matrices (CPU)
- `Ns`: Vector of RHS (CPU)
- `batch_sizes`: Vector of batch sizes to profile (default `[2, 16]`)
- `T`: Floating point type (default `Float64`)
"""
function main_profile(Ms, Ns; batch_sizes = [2, 16], T=Float64)
    println("Executing every function once for NVTX profiling")

    for batch in batch_sizes
        println("Batch size: $batch")
        A_bm, X_bm, B_bm, A_vec, X_vec, B_vec = prepare_batch(Ms, Ns, batch, T, Cint)
        rowPtr, colVal, nzVal, X, Xdat, B, Bdat = prepare_batch_uniform(Ms, Ns, batch, T)

        NVTX.@range "Batch size $batch" begin
            NVTX.@range "cudssBatched" begin 
                cudssbatch(A_vec, X_bm, B_bm; fac="G", view='F')
            end
            NVTX.@range "cudssBatched uniform" begin 
                cudssbatch_uniform(rowPtr, colVal, nzVal, X, B; fac="G", view='F', ubatch_index=-1)
            end
            NVTX.@range "manual" begin 
                manualbatch(A_vec, X_vec, B_vec; fac="G", view='F')
            end
            NVTX.@range "manual fr" begin
                manualrfbatch(A_vec, X_vec, B_vec; fac="G", view='F')
            end
        end
    end

    println("Profiling runs finished")
    return nothing
end

"""
    main_benchmark(Ms, Ns; batch_sizes, T)

Execute each function multiple times, per batch size, for time benchmarking.

# Arguments
- `Ms`: Vector of sparse matrices (CPU)
- `Ns`: Vector of RHS (CPU)
- `batch_sizes`: Vector of batch sizes to profile (default `[2, 16]`)
- `T`: Floating point type (default `Float64`)
"""
function main_benchmark(Ms, Ns; batch_sizes=[2, 16], T=Float64)
    println("Benchmarking every function")

    # ---- Benchmark sweep ----
    batchresults    = Float64[]
    ubatchresults   = Float64[]
    manualresults   = Float64[]
    manualrfresults = Float64[]

    for batch in batch_sizes
        println("Batch size: $batch")
        A_bm, X_bm, B_bm, A_vec, X_vec, B_vec = prepare_batch(Ms, Ns, batch, T, Cint)
        rowPtr, colVal, nzVal, X, Xdat, B, Bdat = prepare_batch_uniform(Ms, Ns, batch, T)

        # Build solver from A_vec (vector of CuSparseMatrixCSR), but use batched dense X/B
        t_batch    = @belapsed cudssbatch($A_vec, $X_bm, $B_bm; fac="G", view='F')
        push!(batchresults, t_batch)
        println("  CudssBatchedSolver time: $(t_batch*1000) ms")

        # CUDSS + uniform batch
        t_ubatch   = @belapsed cudssbatch_uniform($rowPtr, $colVal, $nzVal, $X, $Xdat, $B, $Bdat; fac="G", view='F', ubatch_index=-1)
        push!(ubatchresults, t_ubatch)
        println("  CudssUniBatchedSolver time: $(t_ubatch*1000) ms")

        t_manual   = @belapsed manualbatch($A_vec, $X_vec, $B_vec; fac="G", view='F')
        push!(manualresults, t_manual)
        println("  Manual batch time: $(t_manual*1000) ms")

        t_manualrf = @belapsed manualrfbatch($A_vec, $X_vec, $B_vec; fac="G", view='F')
        push!(manualrfresults, t_manualrf)
        println("  Manual refactorization batch time: $(t_manualrf*1000) ms")
    end

    println("Benchmarking runs finished")

    return batchresults, ubatchresults, manualresults, manualrfresults
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
    exit(0)
end

#=
empty!(ARGS)
push!(ARGS, "--dataset")
push!(ARGS, "/storage/home/hcoda1/0/mtanneau3/Git/BatchNLPSolver.jl/LinearSolverDatasets/DiffOpt/ac_dataset_pglib_opf_case300_ieee.jld2")
push!(ARGS, "--precision")
push!(ARGS, "double")
push!(ARGS, "--nvtx")
=#

# ---- Plot ----
# plot(batchsizes, batchresults;      label="CudssBatchedSolver",
#      xscale=:log2, yscale=:log10, xlabel="Batch size", ylabel="Time (s)", legend=:topleft);
# plot!(batchsizes, manualresults;    label="Manual batch");
# plot!(batchsizes, manualrfresults;  label="Manual refactorization batch",
#       title="CUDSS batched vs manual");
# savefig("benchmark_0_" * case_name * ".png")
# println("Saved figure to diffopt_batch.png")
