#!/usr/bin/env julia
# Baseline (no changepoint) counterpart of sir_changepoints.jl, as in the
# linear example (baseline_and_changepoint.jl): the same SIR model, observation model,
# noise and settings, but with one constant transmission rate beta = 0.25 and no
# changepoints. Profiled with BaselinePLEProblem.
#
# Parameters (log10 scale except rho): log10 gamma, rho, log10 I0, log10 beta.
#
# Run from the repository root (Plots must be available, e.g. in the default
# environment; results and figures are written to examples/sir_output/):
#   julia --project=. -t 16 examples/sir_baseline.jl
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
const TRUE = [log10(0.10), 0.50, -4.0, log10(0.25)]
const NAMES = ["log10_gamma", "rho", "log10_I0", "log10_beta"]

function sir_rhs!(du, u, p, t)
    γ, β = p
    S, I = u
    du[1] = -β * S * I
    du[2] = β * S * I - γ * I
end

"Reported prevalence rho*N*I(t) at t = 0..T (constant transmission rate)."
function simulate(θ)
    γ = 10.0^θ[1]; ρ = θ[2]; I0 = 10.0^θ[3]; β = 10.0^θ[4]
    prob = ODEProblem(sir_rhs!, [1.0 - I0, I0], (0.0, Float64(T)), (γ, β))
    sol = solve(prob, Tsit5(); saveat=1.0, abstol=1e-10, reltol=1e-8)
    sol.retcode == ReturnCode.Success || return fill(NaN, 1, T + 1)
    return reshape([ρ * N * u[2] for u in sol.u], 1, :)
end

Random.seed!(20261203)
clean = simulate(TRUE)
data = clean .* exp.(SIGMA .* randn(size(clean)))

loss = GaussianLogNLL(SIGMA)
objective = θ -> begin
    sim = simulate(θ)
    any(isnan, sim) ? Inf : loss(sim, data)
end

lb = [-2.0, 0.05, -7.0, -6.0]
ub = [ 0.0, 1.00, -2.0,  0.3]

prob0 = BaselinePLEProblem(objective=objective, best_params=TRUE, lb=lb, ub=ub,
                           param_names=NAMES)

ref_opt = MultiStartBOBYQAConfig(n_starts=50, perturbation=0.5, maxeval=4000, seed=1)
opt = MultiStartBOBYQAConfig(n_starts=5, maxeval=4000, seed=1)
options = ProfileOptions(polish=false, samplesize=60)

t_ref = @elapsed prob = refit_reference(prob0; optimizer=ref_opt)
println("Reference fit ($(round(t_ref, digits=1)) s): loss = ", prob.best_loss)
show(DataFrame(parameter=NAMES, true_value=TRUE, estimate=prob.best_params), allrows=true); println()

t_base = @elapsed base = profile_all_parameters(prob; options=options, optimizer=opt)
println("\nBaseline profiles ($(round(t_base, digits=1)) s)")
show(ple_summary(base), allcols=true, allrows=true); println()

# Extend open profiles beyond their bounds, except rho (bound 1 is physical).
ext_idx = [k for k in eachindex(base) if NAMES[k] != "rho" && any(profile_open_sides(base[k]))]
base_ext = copy(base)
t_ext = @elapsed for k in ext_idx
    base_ext[k] = extend_profile(prob, base[k]; options=options, optimizer=opt)
end
println("\nExtension of $(NAMES[ext_idx]) ($(round(t_ext, digits=1)) s)")
show(extension_summary(base, base_ext), allcols=true, allrows=true); println()

CSV.write(joinpath(OUT, "sir_baseline_data.csv"), DataFrame(t=0:T, y=vec(data), y_clean=vec(clean)))
CSV.write(joinpath(OUT, "sir_baseline_reference.csv"),
          DataFrame(parameter=NAMES, true_value=TRUE, estimate=prob.best_params))
CSV.write(joinpath(OUT, "sir_baseline.csv"), ple_summary(base))
CSV.write(joinpath(OUT, "sir_baseline_extension.csv"), extension_summary(base, base_ext))
CSV.write(joinpath(OUT, "sir_baseline_runtimes.csv"),
          DataFrame(step=["reference", "baseline", "extension"], seconds=[t_ref, t_base, t_ext]))

# Figure: PDF in examples/sir_output/, PNG for the documentation page.
const DOCS_FIG = joinpath(@__DIR__, "..", "docs", "src", "assets", "sir")
mkpath(DOCS_FIG)
fig = plot_profiles(base_ext; labels=["log₁₀ γ", "ρ", "log₁₀ I₀", "log₁₀ β"], reference_bounds=(lb, ub))
savefig(fig, joinpath(FIG, "sir_baseline_profiles.pdf"))
savefig(fig, joinpath(DOCS_FIG, "sir_baseline_profiles.png"))
println("\nDone.")
