#!/usr/bin/env julia
# Nonlinear example (Supplementary Material of the application note): SIR model
# with two changepoints in the transmission rate and noisy observations of the
# reported prevalence.
#
# Model (fractions of the population):
#   dS/dt = -beta(t) S I,  dI/dt = beta(t) S I - gamma I,  S(0) = 1 - I0, I(0) = I0
#   beta(t) = beta_l in segment l (changepoints tau = (30, 60)), t = 0..100
#   observation y(t) = rho * N * I(t), log y ~ N(log(rho N I), sigma^2), sigma = 0.1 known
# Parameters (rates and I0 on a log10 scale, so they stay positive, also when a
# profile is extended beyond its bounds):
#   global: log10 gamma, rho, log10 I0; segment-specific: log10 beta_1..3.
# rho is a fraction, so its upper bound 1 is physical and its profile is not
# extended beyond it.
#
# Run from the repository root (Plots must be available, e.g. in the default
# environment; results and figures are written to examples/sir_output/):
#   julia --project=. -t 16 examples/sir_changepoints.jl
using BreakpointProfiles
using OrdinaryDiffEq
using DataFrames, CSV
using Random
using Plots

const OUT = joinpath(@__DIR__, "sir_output")
const FIG = OUT
mkpath(OUT)

const N = 1.0e5
const T = 100
const SIGMA = 0.1
const TRUE_CPS = [30, 60]
const TRUE_NAT = (gamma=0.10, rho=0.50, I0=1e-4, beta=(0.25, 0.07, 0.20))
const TRUE = [log10(0.10), 0.50, -4.0, log10(0.25), log10(0.07), log10(0.20)]
const NAMES = ["log10_gamma", "rho", "log10_I0", "log10_beta_1", "log10_beta_2", "log10_beta_3"]

function sir_rhs!(du, u, p, t)
    γ, β = p
    S, I = u
    du[1] = -β * S * I
    du[2] = β * S * I - γ * I
end

"Reported prevalence rho*N*I(t) at t = 0..T for parameters θ and changepoints cps."
function simulate(θ, cps)
    γ = 10.0^θ[1]; ρ = θ[2]; I0 = 10.0^θ[3]
    βs = (10.0^θ[4], 10.0^θ[5], 10.0^θ[6])
    edges = vcat(0, collect(cps), T)
    u = [1.0 - I0, I0]
    y = Vector{Float64}(undef, T + 1)
    for j in 1:3
        t0, t1 = edges[j], edges[j + 1]
        prob = ODEProblem(sir_rhs!, u, (Float64(t0), Float64(t1)), (γ, βs[j]))
        sol = solve(prob, Tsit5(); saveat=1.0, abstol=1e-10, reltol=1e-8)
        sol.retcode == ReturnCode.Success || return fill(NaN, 1, T + 1)
        for (k, t) in enumerate(t0:t1)
            y[t + 1] = ρ * N * sol.u[k][2]
        end
        u = sol.u[end]
    end
    return reshape(y, 1, :)
end

Random.seed!(20261203)
clean = simulate(TRUE, TRUE_CPS)
data = clean .* exp.(SIGMA .* randn(size(clean)))

loss = GaussianLogNLL(SIGMA)          # -2 log L on the log scale, known sigma
lb = [-2.0, 0.05, -7.0, -6.0, -6.0, -6.0]
ub = [ 0.0, 1.00, -2.0,  0.3,  0.3,  0.3]

prob0 = ODEChangepointPLEProblem(
    simulator = simulate, data = data, loss_fn = loss,
    changepoints = TRUE_CPS, best_params = TRUE, lb = lb, ub = ub,
    param_names = NAMES, n_global = 3, n_segment_specific = 1)

# Reference: wide multi-start search (50 starts, perturbation 50% of the bound
# range), so that the profiles start at the optimum. Profiles: 5-start BOBYQA
# per point. Seeds fixed for reproducibility.
ref_opt = MultiStartBOBYQAConfig(n_starts=50, perturbation=0.5, maxeval=4000, seed=1)
opt = MultiStartBOBYQAConfig(n_starts=5, maxeval=4000, seed=1)
options = ProfileOptions(polish=false, samplesize=60)

t_ref = @elapsed prob = refit_reference(prob0; optimizer=ref_opt)
println("Reference fit ($(round(t_ref, digits=1)) s): loss = ", prob.best_loss)
show(DataFrame(parameter=NAMES, true_value=TRUE, estimate=prob.best_params), allrows=true); println()

t_cond = @elapsed cond = profile_all_parameters(prob; options=options, optimizer=opt)
println("\nConditional profiles ($(round(t_cond, digits=1)) s)")
show(ple_summary(cond), allcols=true, allrows=true); println()

# Extend open profiles beyond their bounds, except rho (bound 1 is physical).
ext_idx = [k for k in eachindex(cond) if NAMES[k] != "rho" && any(profile_open_sides(cond[k]))]
cond_ext = copy(cond)
t_ext = @elapsed for k in ext_idx
    cond_ext[k] = extend_profile(prob, cond[k]; options=options, optimizer=opt)
end
println("\nExtension of $(NAMES[ext_idx]) ($(round(t_ext, digits=1)) s)")
show(extension_summary(cond, cond_ext), allcols=true, allrows=true); println()

t_cp = @elapsed cps = profile_all_changepoints(prob; window=10, optimizer=opt, polish=false)
println("\nChangepoint profiles ($(round(t_cp, digits=1)) s)")
show(cp_summary(cps), allcols=true, allrows=true); println()

t_joint = @elapsed joint = profile_all_parameters_joint(prob; options=options, window=3,
    optimizer=opt, cp_search=:local)
println("\nJoint profiles ($(round(t_joint, digits=1)) s)")
show(ple_summary(joint), allcols=true, allrows=true); println()

CSV.write(joinpath(OUT, "sir_data.csv"), DataFrame(t=0:T, y=vec(data), y_clean=vec(clean)))
CSV.write(joinpath(OUT, "sir_reference.csv"), DataFrame(parameter=NAMES, true_value=TRUE, estimate=prob.best_params))
CSV.write(joinpath(OUT, "sir_conditional.csv"), ple_summary(cond))
CSV.write(joinpath(OUT, "sir_extension.csv"), extension_summary(cond, cond_ext))
CSV.write(joinpath(OUT, "sir_changepoints.csv"), cp_summary(cps))
CSV.write(joinpath(OUT, "sir_joint.csv"), ple_summary(joint))
CSV.write(joinpath(OUT, "sir_runtimes.csv"),
          DataFrame(step=["reference", "conditional", "extension", "changepoint", "joint"],
                    seconds=[t_ref, t_cond, t_ext, t_cp, t_joint]))

# Figures: PDFs in examples/sir_output/, PNGs for the documentation page
# "SIR example" in docs/src/assets/sir/.
const DOCS_FIG = joinpath(@__DIR__, "..", "docs", "src", "assets", "sir")
mkpath(DOCS_FIG)
const LABELS = ["log₁₀ γ", "ρ", "log₁₀ I₀", "log₁₀ β₁", "log₁₀ β₂", "log₁₀ β₃"]
figs = Dict(
    "sir_conditional_profiles" => plot_profiles(cond_ext; labels=LABELS, reference_bounds=(lb, ub)),
    "sir_changepoint_profiles" => plot_cp_profiles(cps; labels=["τ₁", "τ₂"], legend=:topleft),
    "sir_joint_profiles" => plot_profiles(joint; labels=LABELS, reference_bounds=(lb, ub)))
for (name, fig) in figs
    savefig(fig, joinpath(FIG, name * ".pdf"))
    savefig(fig, joinpath(DOCS_FIG, name * ".png"))
end
println("\nDone.")
