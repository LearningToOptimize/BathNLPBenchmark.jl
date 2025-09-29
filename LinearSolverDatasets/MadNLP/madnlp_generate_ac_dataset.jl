using LinearAlgebra
using SparseArrays
using JLD2
using ExaModels
using MadNLP

using CUDA
using CUDA.CUSPARSE
using CUDSS

using BenchmarkTools
using Plots
using Statistics

include("acopf.jl")

filename = "pglib_opf_case14_ieee.m"

dataset_size = 3200

backend = nothing

model, nbus, ngen, nlines = create_parametric_ac_power_model(filename; backend = backend)

# Build a new MadNLP instance and solve it to optimality.
# We switch to condensed KKT as this is the system solved on the GPU.
solver = MadNLPSolver(
    model;
    kkt_system=MadNLP.SparseCondensedKKTSystem,
    equality_treatment=MadNLP.RelaxEquality,
    linear_solver=LDLSolver,
    tol=1e-8,
)
MadNLP.solve!(solver)

# Get augmented KKT system. This is the matrix solved internally in MadNLP
K = solver.kkt.aug_com
n = size(K, 1)

# # Solve linear system manually with CHOLMOD
b = ones(n)  # RHS
# x = zeros(n) # solution
# chol_factorization = cholesky(Symmetric(K, :L))
# x = chol_factorization \ b

# # Solve linear system with cuDSS
K_gpu = CuSparseMatrixCSR(K)
# solver = CudssSolver(K_gpu, "S", 'L')

b_gpu = CUDA.zeros(Float64, n); copyto!(b_gpu, b)
x_gpu = CUDA.zeros(Float64, n)

# cudss("analysis", solver, x_gpu, b_gpu)
# cudss("factorization", solver, x_gpu, b_gpu)
# cudss("solve", solver, x_gpu, b_gpu)


function prepare(batch)
    # batchK = [CuSparseMatrixCSR(K + i/batch * I) for i in 1:batch];
    batchK = [CuSparseMatrixCSR(K) for _ in 1:batch];
    X = [CUDA.zeros(Float64, n) for _ in 1:batch];
    # B = [begin b_gpu = CUDA.zeros(Float64, n); copyto!(b_gpu, 2*i/batch * b); b_gpu end for i in 1:batch]
    B = [begin b_gpu = CUDA.zeros(Float64, n); copyto!(b_gpu, b); b_gpu end for _ in 1:batch]

    return batchK, X, B
end

function cudssbatch(batchK, X, B; fac="S",view='L')
    CUDA.@sync begin
        batchsolver = CudssBatchedSolver(batchK,fac,view)
        cudss("analysis", batchsolver, X, B)
        cudss("factorization", batchsolver, X, B)
        cudss("solve", batchsolver, X, B)
    end
end
cudssbatch([K_gpu], [x_gpu], [b_gpu])

function manualbatch(batchK, X, B; fac="S",view='L')
    CUDA.@sync for (K, x, b) in zip(batchK, X, B)
        solver = CudssSolver(K, fac, view)
        cudss("analysis", solver, x, b)
        cudss("factorization", solver, x, b)
        cudss("solve", solver, x, b)
    end
end
manualbatch([K_gpu], [x_gpu], [b_gpu])

function manualrfbatch(batchK, X, B; fac="S",view='L')
    CUDA.@sync begin
        solver = CudssSolver(batchK[1], fac, view)
        flag=true
        for (K, x, b) in zip(batchK, X, B)
            if flag
                cudss("analysis", solver, x, b)
                cudss("factorization", solver, x, b)
                flag = false
            else
                cudss_set(solver, K)
                cudss("refactorization", solver, x, b)
            end
            cudss("solve", solver, x, b)
        end
    end
end
manualrfbatch([K_gpu], [x_gpu], [b_gpu])

batchresults = []
manualresults = []
manualrfresults = []
batchsizes = [2^i for i in 1:8]
for batch in batchsizes
    batchK1, X1, B1 = prepare(batch)
    batchresult = @benchmark cudssbatch($batchK1, $X1, $B1) samples=5
    push!(batchresults, median(batchresult.times)/1e9)

    batchK2, X2, B2 = prepare(batch)
    manualresult = @benchmark manualbatch($batchK2, $X2, $B2) samples=5
    push!(manualresults, median(manualresult.times)/1e9)

    batchK3, X3, B3 = prepare(batch)
    manualrfresult = @benchmark manualrfbatch($batchK3, $X3, $B3) samples=5
    push!(manualrfresults, median(manualrfresult.times)/1e9)

    X1mat = hcat(Array.(X1)...)
    batch_vs_manual     = maximum(abs.(X1mat .- hcat(Array.(X2)...)))
    batch_vs_manualrf   = maximum(abs.(X1mat .- hcat(Array.(X3)...)))
    @info "Trial with batch size $batch" batchresults[end] manualresults[end] manualrfresults[end] batch_vs_manual batch_vs_manualrf
end

plot(batchsizes, manualresults, lc=:black, label="CUDSS Loop")
plot!(batchsizes, batchresults, lc=:red, label="CUDSS Batch")
plot!(batchsizes, manualrfresults, lc=:black, linestyle=:dash, label="CUDSS RF Loop")
xlabel!("Batch size")
ylabel!("Median time (s)")
savefig("batchplotsame.pdf")