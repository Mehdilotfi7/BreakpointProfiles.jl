using BreakpointProfiles
using Test
using LinearAlgebra

# Analytical examples (documented step by step on the docs page "Analytical
# examples"). Both models are ODEs that are evaluated with their closed-form
# solution, not with the numerical ODE solver:
#
#   baseline:    u̇(t) = a,     u(0) = u0          ⇒ u(t) = u0 + a t
#   changepoint: u̇(t) = a(t),  u(0) = u0, a(t) = a⁽¹⁾ (t ≤ τ), a⁽²⁾ (t > τ)
#                integrated segment by segment, restarting at τ from u(τ):
#                u(t) = u0 + a⁽¹⁾ t                       (t ≤ τ)
#                u(t) = u0 + a⁽¹⁾ τ + a⁽²⁾ (t − τ)        (t > τ)
#
# Data are noise-free (t = 0..50, u0 = 5, a = 0.2 / a⁽¹⁾ = 0.2, a⁽²⁾ = 0.5,
# τ = 20) and the loss is the sum of squares, the -2 log-likelihood for
# Gaussian errors with σ = 1. For fixed τ the solution is linear in the
# parameters, u = X(τ) θ, so every profile has a closed form; the exact values
# below are computed with rational arithmetic.

const TS = 0:50
const Δ = chi2_threshold()

ode_solution_baseline(θ) = [θ[1] + θ[2] * t for t in TS]
function ode_solution_cp(θ, τ)
    u0, a1, a2 = θ
    return [t <= τ ? u0 + a1 * t : u0 + a1 * τ + a2 * (t - τ) for t in TS]
end

design_baseline() = Rational{BigInt}[ones(Int, length(TS)) collect(TS)]
design_cp(τ) = Rational{BigInt}[ones(Int, length(TS)) [min(t, τ) for t in TS] [max(t - τ, 0) for t in TS]]

# exact profile of parameter i for a linear model with exact fit:
# PL_i(θ_i) = RSS_min + (θ_i - θ̂_i)^2 / [(XᵀX)⁻¹]_ii
function exact_fit(X, y)
    G = inv(X' * X)
    θ̂ = G * (X' * y)
    rss = sum(abs2, y - X * θ̂)
    return θ̂, rss, diag(G)
end
exact_ci(θ̂i, rss, gii, ref) = (Float64(θ̂i) - sqrt((ref + Δ - Float64(rss)) * Float64(gii)),
                               Float64(θ̂i) + sqrt((ref + Δ - Float64(rss)) * Float64(gii)))

const OPT = NLoptPLEConfig(algorithm=:LN_BOBYQA, xtol_rel=1e-10, maxeval=5000)
const OPTS = ProfileOptions(polish=false)

@testset "Analytical example 1: baseline ODE u̇ = a" begin
    θtrue = Rational{BigInt}[5, 1 // 5]
    X = design_baseline()
    y = X * θtrue
    θ̂, rss, g = exact_fit(X, y)
    @test θ̂ == θtrue && rss == 0
    @test X' * X == [51 1275; 1275 42925]

    data = Float64.(y)
    prob = BaselinePLEProblem(objective=θ -> sum(abs2, ode_solution_baseline(θ) .- data),
                              best_params=[5.0, 0.2], lb=[0.0, 0.0], ub=[10.0, 1.0],
                              param_names=["u0", "a"])
    profs = profile_all_parameters(prob; optimizer=OPT, options=OPTS)
    for k in 1:2
        lo, hi = exact_ci(θ̂[k], rss, g[k], 0.0)
        @test profs[k].best_loss ≈ 0 atol=1e-10
        @test profs[k].ci_lower ≈ lo rtol=1e-5
        @test profs[k].ci_upper ≈ hi rtol=1e-5
    end
    # the documented values
    @test profs[1].ci_lower ≈ 4.45908 atol=1e-5
    @test profs[1].ci_upper ≈ 5.54092 atol=1e-5
end

@testset "Analytical example 2: changepoint ODE u̇ = a(t)" begin
    θtrue = Rational{BigInt}[5, 1 // 5, 1 // 2]
    y = design_cp(20) * θtrue
    data = reshape(Float64.(y), 1, :)
    prob = ODEChangepointPLEProblem(
        simulator = (θ, cps) -> reshape(ode_solution_cp(θ, cps[1]), 1, :),
        data = data, loss_fn = GaussianNLL(1.0), changepoints = [20],
        best_params = [5.0, 0.2, 0.5], lb = [0.0, 0.0, 0.0], ub = [10.0, 1.0, 1.0],
        param_names = ["u0", "a1", "a2"], n_global = 1, n_segment_specific = 1)

    # closed-form solution agrees with the design-matrix form
    @test ode_solution_cp([5.0, 0.2, 0.5], 20) ≈ Float64.(y)
    @test ode_solution_cp([5.0, 0.2, 0.5], 20)[[1, 21, 51]] ≈ [5.0, 9.0, 24.0]

    # conditional profiles (τ fixed at 20)
    θ̂, rss, g = exact_fit(design_cp(20), y)
    @test θ̂ == θtrue && rss == 0
    cond = profile_all_parameters(prob; optimizer=OPT, options=OPTS)
    for k in 1:3
        lo, hi = exact_ci(θ̂[k], rss, g[k], 0.0)
        @test cond[k].ci_lower ≈ lo rtol=1e-5
        @test cond[k].ci_upper ≈ hi rtol=1e-5
    end

    # changepoint profile: PL(τ) = RSS(τ), window 13..27
    cp = profile_changepoint(prob, 1; window=7, optimizer=OPT, polish=false)
    exact_rss = Dict(τ => Float64(exact_fit(design_cp(τ), y)[2]) for τ in 13:27)
    for (τ, l) in zip(cp.candidate_cps, cp.losses)
        @test l ≈ exact_rss[τ] atol=1e-6
    end
    @test exact_rss[16] ≈ 86769 / 22610
    @test cp_confidence_set(cp).set == collect(16:24)
    @test cp_confidence_set(cp).identifiable

    # joint profiles (τ re-fitted within 16..24): lower envelope of the
    # conditional parabolas at each τ; reference loss 0 at τ = 20
    joint = profile_all_parameters_joint(prob; window=4, optimizer=OPT, options=OPTS,
                                         parallel_over_parameters=false)
    for k in 1:3
        lo, hi = Inf, -Inf
        for τ in 16:24
            θτ, rssτ, gτ = exact_fit(design_cp(τ), y)
            Float64(rssτ) <= Δ || continue
            l, h = exact_ci(θτ[k], rssτ, gτ[k], 0.0)
            lo, hi = min(lo, l), max(hi, h)
        end
        @test joint[k].ci_lower ≈ lo rtol=1e-4
        @test joint[k].ci_upper ≈ hi rtol=1e-4
    end
    @test joint[1].ci_lower ≈ 4.18172 atol=1e-4
    @test joint[1].ci_upper ≈ 5.84363 atol=1e-4
end
