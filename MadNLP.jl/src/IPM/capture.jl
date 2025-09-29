using JLD2
using SparseArrays
# using LinearAlgebra

mutable struct LinearSystemData
    lhs_matrices::Vector{Any}
    rhs_vectors::Vector{Any}
    iteration_numbers::Vector{Int}
    trial_numbers::Vector{Int}
    system_types::Vector{String}
end
const LINEAR_SYSTEM_STORAGE = LinearSystemData([], [], [], [], [])
function reset_linear_system_storage!()
    empty!(LINEAR_SYSTEM_STORAGE.lhs_matrices)
    empty!(LINEAR_SYSTEM_STORAGE.rhs_vectors)
    empty!(LINEAR_SYSTEM_STORAGE.iteration_numbers)
    empty!(LINEAR_SYSTEM_STORAGE.trial_numbers)
    empty!(LINEAR_SYSTEM_STORAGE.system_types)
end
function save_linear_systems_to_file(filename::String)
    if isempty(LINEAR_SYSTEM_STORAGE.lhs_matrices)
        println("Warning: No linear systems to save")
        return
    end
    
    println("Saving $(length(LINEAR_SYSTEM_STORAGE.lhs_matrices)) linear systems to $filename")
    
    jldopen(filename, "w") do file
        file["lhs_matrices"] = LINEAR_SYSTEM_STORAGE.lhs_matrices
        file["rhs_vectors"] = LINEAR_SYSTEM_STORAGE.rhs_vectors
        file["iteration_numbers"] = LINEAR_SYSTEM_STORAGE.iteration_numbers
        file["trial_numbers"] = LINEAR_SYSTEM_STORAGE.trial_numbers
        file["system_types"] = LINEAR_SYSTEM_STORAGE.system_types
        file["num_systems"] = length(LINEAR_SYSTEM_STORAGE.lhs_matrices)
    end
end
get_linear_system_count() = length(LINEAR_SYSTEM_STORAGE.lhs_matrices)

function extract_kkt_matrix(kkt::AbstractKKTSystem)
    # Extract the matrix from different KKT system types
    if hasfield(typeof(kkt), :aug_com)
        # For sparse systems, use aug_com.
        return copy(kkt.aug_com)
    elseif hasfield(typeof(kkt), :linear_solver) && hasfield(typeof(kkt.linear_solver), :full)
        # For dense systems, get matrix from linear solver
        return copy(kkt.linear_solver.full)
    else
        println("Warning: Unknown KKT system type: $(typeof(kkt))")
        return nothing
    end
end

function determine_system_type(n_trial)
    funcs = []
    for frame in stacktrace()
        func_name = string(frame.func)
        push!(funcs, func_name)
        if occursin("initialize_dual", func_name)
            return "initialize_dual"
        elseif occursin("second_order_correction", func_name)
            return "second_order_correction"
        elseif occursin("inertia_correction", func_name)
            if n_trial == -1
                return "regular"
            else
                return "inertia_correction"
            end
            return "inertia_correction"
        elseif occursin("restore", func_name)
            return "restore"
        elseif occursin("robust", func_name)
            return "robust"
        elseif occursin("regular", func_name)
            return "newton"
        end
    end
    Base.@warn "Unknown system type from stacktrace" funcs[5:end]
    return "unknown"
end

function capture_linear_system!(kkt::AbstractKKTSystem, rhs, iteration::Int, n_trial::Int)
    try
        lhs_matrix = extract_kkt_matrix(kkt)
        if lhs_matrix === nothing
            return
        end
        
        rhs_vector = copy(full(rhs))
        
        system_type = determine_system_type(n_trial)
        
        push!(LINEAR_SYSTEM_STORAGE.lhs_matrices, lhs_matrix)
        push!(LINEAR_SYSTEM_STORAGE.rhs_vectors, rhs_vector)
        push!(LINEAR_SYSTEM_STORAGE.iteration_numbers, iteration)
        push!(LINEAR_SYSTEM_STORAGE.trial_numbers, n_trial)
        push!(LINEAR_SYSTEM_STORAGE.system_types, system_type)
        
        Base.@info "Captured linear system: iter=$iteration, type=$system_type, size=$(size(lhs_matrix))"
        if n_trial != -1
            Base.@warn "Correction was used: n_trial=$n_trial"
        end
        
    catch e
        Base.@warn "Warning: Failed to capture linear system: $e"
    end
end