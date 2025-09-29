#=
Script to generate a dataset of AC OPF problems and their sensitivities

Inputs:
- Matpower case name (string): `matpower_case_name`. This case should be available in PGLib.

Outputs:
- JLD2 file containing:
    - `loads`: Matrix where each column is a sampled load profile.
    - `Ms`: Vector of sparse matrices representing the M matrix in the sensitivity system for each load profile. These are the LHS matrices in our linear systems.
    - `Ns`: Vector of sparse matrices representing the N matrix in the sensitivity system for each load profile. These are the RHS matrices in our linear systems.
=#

using JuMP
using PowerModels
using PGLib
using Ipopt
using DiffOpt
using Distributions
using Random
using SparseArrays
using JLD2

function scaled_distribution_sampler(
    original_parameters::Vector{VariableRef},
    num_s::F;
    rng::AbstractRNG = Random.GLOBAL_RNG,
    scaler_multiplier::Distribution = Uniform(0.8, 1.25),
    distribution::Distribution = MvLogNormal(
        fill(-(1.05 .^ 2) ./ 2.0, length(original_parameters)),
        1.05,
    ),
) where {F<:Integer}
    column_scales = rand(rng, scaler_multiplier, num_s)
    parameter_samples = rand(rng, distribution, num_s)

    for n = 1:num_s
        parameter_samples[:, n] =
            parameter_value.(original_parameters) .* parameter_samples[:, n] .*
            column_scales[n]
    end
    return parameter_samples
end

include(joinpath(@__DIR__, "diffopt_utils.jl"))

network_formulation = ACPPowerModel

matpower_case_name = "pglib_opf_case300_ieee"

network_data = make_basic_network(pglib(matpower_case_name))

# The problem to iterate over
model = DiffOpt.nonlinear_diff_model(Ipopt.Optimizer)

num_loads = length(network_data["load"])

@variable(model, load_scaler[i = 1:num_loads] in MOI.Parameter.(1.0))

for (str_i, l) in network_data["load"]
    i = parse(Int, str_i)
    l["pd"] = load_scaler[i] * l["pd"]
    l["qd"] = load_scaler[i] * l["qd"]
end

pm = instantiate_model(
    network_data,
    network_formulation,
    PowerModels.build_opf;
    setting = Dict("output" => Dict("branch_flows" => true, "duals" => true)),
    jump_model = model,
)

# solve
# set_optimizer(model, optimizer_with_attributes(Ipopt.Optimizer, 
#         "print_level" => 0,
#         "hsllib" => HSL_jll.libhsl_path,
#         "linear_solver" => "ma27"
#     )
# )

@time JuMP.optimize!(model)
JuMP.termination_status(model)

# --- FORWARD PERTURBATION: set an "input sensitivity" on xt (∂/∂x_t direction)
DiffOpt.empty_input_sensitivities!(model)         # clear any residual inputs

loads = scaled_distribution_sampler(load_scaler, 10024; rng=Random.MersenneTwister(1234))
δs = 0.01 .* sprand(10024, num_loads, 0.1)' # for now this is useless as we are grabing the system for the entire jacobian

Ms = SparseMatrixCSC{Float64, Int}[]
Ns = SparseMatrixCSC{Float64, Int}[]

for (load_, δ) in zip(eachcol(loads), eachcol(δs))
    @time begin
        set_parameter_value.(load_scaler, load_)
        DiffOpt.set_forward_parameter.(model, load_scaler, δ)
        DiffOpt.forward_differentiate!(model)
        M, N = extract_sensitivity_system(model)
        J, status = _inertia_correction(
            M,
            model,
        )
        # push
        if status == 0
            push!(Ms, J)
            push!(Ns, N)
        end
    end
end

@save "ac_dataset_$(matpower_case_name).jld2" loads Ms Ns