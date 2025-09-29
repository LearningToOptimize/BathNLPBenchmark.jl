#=
Script to generate a dataset of sensitivity systems from DiffOpt.jl for the inverse kinematics of a 2dof planar arm.

Reference: https://github.com/jump-dev/DiffOpt.jl/blob/master/docs/src/examples/Planar_Arm_Example.jl

Inputs:
- None

Outputs:
- JLD2 file containing:
    - `x_t`: Vector of x target positions.
    - `y_t`: Vector of y target positions.
    - `Ms`: Vector of sparse matrices representing the M matrix in the sensitivity system for each target position. These are the LHS matrices in our linear systems.
    - `Ns`: Vector of sparse matrices representing the N matrix in the sensitivity system for each target position. These are the RHS matrices in our linear systems.

=#

using JuMP
using DiffOpt
using Ipopt
using SparseArrays

include(joinpath(@__DIR__, "diffopt_utils.jl"))

function ik_angles(x, y; l1 = 1.0, l2 = 1.0, elbow_up = true)
    c2 = (x^2 + y^2 - l1^2 - l2^2) / (2 * l1 * l2)
    θ2 = elbow_up ? acos(clamp(c2, -1, 1)) : -acos(clamp(c2, -1, 1))
    k1 = l1 + l2 * cos(θ2)
    k2 = l2 * sin(θ2)
    θ1 = atan(y, x) - atan(k2, k1)
    return θ1, θ2
end

l1 = 1.0;
l2 = 1.0;
reach = l1 + l2
δ = 0.01

x_t = rand(-reach:0.01:reach)
y_t = rand(-reach:0.01:reach)

function test_diffopt_ik(x_t, y_t, δ; l1 = 1.0, l2 = 1.0)
    # --- Build a differentiable NLP with DiffOpt’s nonlinear mode
    model = DiffOpt.nonlinear_diff_model(Ipopt.Optimizer)
    set_silent(model)

    # Parameters modeled as DiffOpt Parameters (front-end variables with special role)
    @variable(model, xt in Parameter(x_t))
    @variable(model, yt in Parameter(y_t))

    # Decision variables
    @variable(model, θ1)
    @variable(model, θ2)

    # Objective + constraints
    @objective(model, Min, θ1^2 + θ2^2)
    @constraint(model, l1 * cos(θ1) + l2 * cos(θ1 + θ2) == xt)
    @constraint(model, l1 * sin(θ1) + l2 * sin(θ1 + θ2) == yt)

    # Warm start via closed-form IK
    θ1₀, θ2₀ = ik_angles(x_t, y_t; elbow_up=true)
    set_start_value(θ1, θ1₀)
    set_start_value(θ2, θ2₀)

    optimize!(model)
    status = termination_status(model)
    success = (status == MOI.OPTIMAL || status == MOI.LOCALLY_SOLVED)
    if !success
        return success, (spzeros(0, 0), spzeros(0, 0))
    end
    # --- FORWARD PERTURBATION: set an "input sensitivity" on xt (∂/∂x_t direction)
    DiffOpt.empty_input_sensitivities!(model)         # clear any residual inputs
    DiffOpt.set_forward_parameter(model, xt, δ)       # push δ perturbation in the xt-parameter channel
    DiffOpt.forward_differentiate!(model)
    return success, extract_sensitivity_system(model)
end

#### on cpu, we just do:
# M, N = test_diffopt_ik(x_t, y_t, δ; l1 = l1, l2 = l2)
# Sensitivity of the solution (primal-dual_constraints-dual_bounds) w.r.t. the parameters
# K = model_nlp.input_cache.factorization(M, model_nlp)
# if isnothing(K)
#     return zeros(size(M, 1), size(N, 2)), K, N
# end
# ∂s = zeros(size(M, 1), size(N, 2))
# # ∂s = - (K \ N) # Sensitivity
# DiffOpt.NonLinearProgram.ldiv!(∂s, K, N)

# Create JLD2 dataset of a large batch Ms and Ns
using JLD2
batch_size = 2^10

x_t = rand(-reach:0.01:reach, batch_size)
y_t = rand(-reach:0.01:reach, batch_size)
Ms = SparseMatrixCSC{Float64, Int}[]
Ns = SparseMatrixCSC{Float64, Int}[]
for i in 1:batch_size
    success, (M, N) = test_diffopt_ik(x_t[i], y_t[i], δ; l1 = l1, l2 = l2)
    if success
        push!(Ms, M)
        push!(Ns, N)
    end
end
@save "diffopt_ik_batch.jld2" x_t y_t Ms Ns

#dataset card:
#=
name: DiffOptSystems
description: Dataset of sensitivity systems from DiffOpt.jl. Their solution gives the sensitivity of the optimal solution wrt the parameters.

Included problems:
- Inverse kinematics of a 2dof planar arm (3200 systems of size ~6x6) https://github.com/jump-dev/DiffOpt.jl/blob/master/docs/src/examples/Planar_Arm_Example.jl
=#
