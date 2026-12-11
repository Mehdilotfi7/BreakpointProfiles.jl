# Baseline and changepoint-aware profiling for two ODE models with exact
# solutions (see the docs page "Analytical examples" for the derivation and the
# exact profiles and intervals):
#
#   without changepoint: u̇ = a,    u(0) = u0  ⇒  u(t) = u0 + a t
#   with changepoint:    u̇ = a(t), u(0) = u0, a(t) = a1 (t ≤ τ), a2 (t > τ);
#                        u0 is global, a is segment-specific. Integrating
#                        segment by segment and restarting at τ from u(τ):
#                        u(t) = u0 + a1 t                  (t ≤ τ)
#                        u(t) = u0 + a1 τ + a2 (t − τ)     (t > τ)
#
# Both models are evaluated with these exact solutions, not with a numerical
# ODE solver. Data: t = 0..50, no noise; loss: sum of squares (the -2
# log-likelihood for Gaussian errors with σ = 1).
using BreakpointProfiles
using DataFrames
using Plots

optimizer = NLoptPLEConfig(algorithm=:LN_BOBYQA, xtol_rel=1e-5, maxeval=2000)
options = ProfileOptions(samplesize=20, polish=false, smooth_jumps=false)

# exact solution of u̇ = a: u(t) = u0 + a t
baseline_objective = p -> sum((p[1] .+ p[2] .* (0:50) .- (5.0 .+ 0.2 .* (0:50))).^2)
baseline = BaselinePLEProblem(
    objective = baseline_objective,
    best_params = [5.0, 0.2],
    best_loss = 0.0,
    lb = [0.0, 0.0],
    ub = [10.0, 1.0],
    param_names = ["u0", "a"]
)
baseline_profiles = profile_all_parameters(baseline; options=options, optimizer=optimizer)
println("Baseline model")
show(ple_summary(baseline_profiles), allcols=true, allrows=true)

# exact solution of u̇ = a(t) with the rate switching from a1 to a2 at cp
function piecewise_linear(params, cps)
    u0, a1, a2 = params
    cp = cps[1]
    values = [t < cp ? u0 + a1 * t : u0 + a1 * cp + a2 * (t - cp) for t in 0:50]
    return reshape(values, 1, :)
end

true_params = [5.0, 0.2, 0.5]
data = piecewise_linear(true_params, [20])
changepoint_objective = (params, cps) -> sum((piecewise_linear(params, cps) .- data).^2)
changepoint_problem = ODEChangepointPLEProblem(
    objective = changepoint_objective,
    data = data,
    loss_fn = (sim, data) -> sum((sim .- data).^2),
    changepoints = [20],
    best_params = true_params,
    best_loss = 0.0,
    lb = [0.0, 0.0, 0.0],
    ub = [10.0, 1.0, 1.0],
    param_names = ["u0", "a1", "a2"],
    n_global = 1,
    n_segment_specific = 1
)

conditional = profile_all_parameters(changepoint_problem; options=options, optimizer=optimizer)
println("\nConditional profiles")
show(ple_summary(conditional), allcols=true, allrows=true)

cp_profile = profile_changepoint(changepoint_problem, 1; window=7, optimizer=optimizer)
println("\nChangepoint profile")
show(cp_summary([cp_profile]), allcols=true, allrows=true)

joint = profile_all_parameters_joint(
    changepoint_problem;
    window=4,
    n_points=20,
    optimizer=optimizer,
    parallel_over_parameters=false
)
println("\nJoint profiles")
show(ple_summary(joint), allcols=true, allrows=true)

figure_dir = joinpath(@__DIR__, "..", "docs", "src", "assets", "examples")
mkpath(figure_dir)
fig = plot_profiles(baseline_profiles; labels=["u₀", "a"],
                    title="Without changepoint: baseline profiles")
savefig(fig, joinpath(figure_dir, "baseline_profiles.png"))
fig = plot_profiles(conditional; labels=["u₀", "a⁽¹⁾", "a⁽²⁾"],
                    title="With changepoint: conditional profiles (τ = 20 fixed)")
savefig(fig, joinpath(figure_dir, "conditional_profiles.png"))
fig = plot_cp_profiles([cp_profile]; labels=["τ"], title="Changepoint profile")
savefig(fig, joinpath(figure_dir, "changepoint_profile.png"))
fig = plot_profiles(joint; labels=["u₀", "a⁽¹⁾", "a⁽²⁾"],
                    title="With changepoint: joint profiles (τ re-fitted, w = 4)")
savefig(fig, joinpath(figure_dir, "joint_profile.png"))
println("\nSaved documentation figures to $figure_dir")
