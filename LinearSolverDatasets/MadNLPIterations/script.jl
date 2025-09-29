using MadNLP, ExaModels, Random
using OpenCL, pocl_jll
using MadNLPGPU, CUDA
include("../MadNLP/examodels_acopf_constructor.jl")

@allowscalar begin

    # base_data = _parse_ac_data("pglib_opf_case89_pegase.m", nothing, T=Float64)
    base_data = _parse_ac_data("pglib_opf_case89_pegase.m", CUDABackend(), T=Float64)
    seed = length(ARGS) > 0 ? parse(Int, ARGS[1]) : 1

    function perturb_data(data, seed)
        OpenCL.@allowscalar begin  # FIXME
            rng = Random.MersenneTwister(seed)
            
            n_buses = length(data.bus)
            pd_factors = 0.8 .+ 0.4 .* rand(rng, n_buses)
            qd_factors = 0.8 .+ 0.4 .* rand(rng, n_buses)
            
            current_data = [(b.i, b.pd, b.gs, b.qd, b.bs) for b in data.bus]
            
            new_bus_data = [(i, pd * pd_factors[idx], gs, qd * qd_factors[idx], bs) 
                            for (idx, (i, pd, gs, qd, bs)) in enumerate(current_data)]
            
            new_bus = similar(data.bus)
            
            for (idx, (i, pd, gs, qd, bs)) in enumerate(new_bus_data)
                new_bus[idx] = (i=i, pd=pd, gs=gs, qd=qd, bs=bs)
            end
        end
        
        return (
            bus = new_bus,
            gen = data.gen,
            arc = data.arc,
            branch = data.branch,
            ref_buses = data.ref_buses,
            vmax = data.vmax,
            vmin = data.vmin,
            pmax = data.pmax,
            pmin = data.pmin,
            qmax = data.qmax,
            qmin = data.qmin,
            rate_a = data.rate_a,
            angmax = data.angmax,
            angmin = data.angmin,
        )
    end


    solver = MadNLPSolver(first(create_parametric_ac_power_model(
            "pglib_opf_case89_pegase.m",
            backend=CUDABackend(),
            # backend=nothing,
            T=Float64,
            data=perturb_data(base_data, seed))
        );
        kkt_system=MadNLP.SparseCondensedKKTSystem,
        equality_treatment=MadNLP.RelaxEquality,
        linear_solver=CUDSSSolver
        # linear_solver=LapackCPUSolver
    )
    MadNLP.solve!(solver)

    MadNLP.save_linear_systems_to_file("madnlp_spcond_relax_acopf_89_pegase_s$seed.jld2")
    # MadNLP.save_linear_systems_to_file("cpu_madnlp_spcond_relax_acopf_89_pegase_s$seed.jld2")
end