using JuMP
using DiffOpt

"""
    extract_sensitivity_system(model::JuMP.Model)

Extracts the sensitivity system matrices M and N from a JuMP model that uses DiffOpt.
These matrices can be used to analyze how changes in parameters affect the solution of the optimization problem.

Requires the model to be feasible, that it has been solved with DiffOpt wrapper, is nonlinear, and the user has called:
 - `DiffOpt.set_forward_parameter`
 - `DiffOpt.forward_differentiate!(model)`

# Steps
1. Access the underlying DiffOpt model and its cache: `model.moi_backend.diff.model`.
2. Structure the solution and bounds using DiffOpt's internal function: `_compute_solution_and_bounds`.
3. Build the sensitivity matrices M and N using DiffOpt's internal function: `_build_sensitivity_matrices`.
"""
function extract_sensitivity_system(model::JuMP.Model)
    model_nlp = model.moi_backend.diff.model

    # Solution and bounds
    X,
    V_L,
    X_L,
    V_U,
    X_U,
    leq_locations,
    geq_locations,
    ineq_locations,
    has_up,
    has_low,
    cons = DiffOpt.NonLinearProgram._compute_solution_and_bounds(model_nlp)

    M, N = DiffOpt.NonLinearProgram._build_sensitivity_matrices(
        model_nlp,
        cons,
        X,
        V_L,
        X_L,
        V_U,
        X_U,
        leq_locations,
        geq_locations,
        ineq_locations,
        has_up,
        has_low,
    )
    return M, N
end

function _inertia_correction(
    M::SparseArrays.SparseMatrixCSC,
    num_cons::Int,
    num_w::Int;
    st::T = 1e-6,
    max_corrections::Int = 50,
) where {T<:Real}
    diag_mat = ones(size(M, 1))
    diag_mat[(num_w+1):(num_w+num_cons)] .= -1
    diag_mat = SparseArrays.spdiagm(diag_mat)
    J = M + st * diag_mat
    K = lu(J; check = false)
    status = K.status
    num_c = 1
    while status == 1 && num_c < max_corrections
        J = J + st * diag_mat
        K = lu(J; check = false)
        status = K.status
        num_c += 1
    end
    if status != 0
        @warn "Inertia correction failed."
        return nothing
    end
    return J, status
end

function _inertia_correction(
    M::SparseArrays.SparseMatrixCSC, # Jacobian of KKT system
    model_jump::Model, # Model to extract number of variables and constraints
    st::T = 1e-6, # Step size for inertia correction
    max_corrections::Int = 50, # Maximum number of corrections
) where {T<:Real}
    model = model_jump.moi_backend.diff.model
    num_w =
        DiffOpt.NonLinearProgram._get_num_primal_vars(model) +
        length(model.cache.leq_locations) +
        length(model.cache.geq_locations)
    num_cons = DiffOpt.NonLinearProgram._get_num_constraints(model)
    # Factorization
    K = SparseArrays.lu(M; check = false)
    # Inertia correction
    status = K.status
    J, status = if status == 1
        @info "Inertia correction needed. 
            Attempting correction by adding diagonal matrix with positive values for the Jacobian of the stationary equations
            and negative values for the Jacobian of the constraints."
        _inertia_correction(
            M,
            num_cons,
            num_w;
            st = st,
            max_corrections = max_corrections,
        )
    else
        M, 0
    end
    return J, status
end

