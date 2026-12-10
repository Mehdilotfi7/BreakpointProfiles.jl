using BreakpointProfiles
using Test
using Random
using Statistics

# Two channels sharing the slope b: ch1 = a + b·s, ch2 = scale·(c + b·s), s = t/100.
function two_channel_problem(loss; scale=1.0, seed=11, n=100)
    rng = MersenneTwister(seed)
    s = collect(0:n-1) ./ 100
    θtrue = [1.0, 0.5, 2.0]
    sim(θ) = vcat((θ[1] .+ θ[2] .* s)', (scale .* (θ[3] .+ θ[2] .* s))')
    data = sim(θtrue) .+ vcat((0.1 .* randn(rng, n))', (scale * 0.3 .* randn(rng, n))')
    prob = ODEChangepointPLEProblem(
        simulator = (θ, cps) -> sim(θ),
        data = data,
        loss_fn = loss,
        changepoints = Int[],
        best_params = copy(θtrue),
        lb = [-5.0, -5.0, -5.0],
        ub = [5.0, 5.0, 5.0],
        param_names = ["a", "b", "c"],
        n_global = 3,
        n_segment_specific = 0
    )
    return prob, sim, data
end

const OPT = NLoptPLEConfig(algorithm=:LN_BOBYQA, xtol_rel=1e-8, maxeval=4000)
const OPTS = ProfileOptions(samplesize=30, polish=false)

@testset "chi2_threshold quantiles" begin
    @test chi2_threshold() == 3.8414588206941285
    @test chi2_threshold(1, 0.99) ≈ 6.634896601021214 rtol=1e-10
    @test chi2_threshold(1, 0.68) ≈ 0.9889464814780 rtol=1e-8
    @test chi2_threshold(2, 0.95) ≈ 5.991464547107979 rtol=1e-10
    @test chi2_threshold(3, 0.95) ≈ 7.814727903251178 rtol=1e-10
    @test chi2_threshold(5, 0.90) ≈ 9.236356899781123 rtol=1e-10
    @test_throws ArgumentError chi2_threshold(0, 0.95)
    @test_throws ArgumentError chi2_threshold(1, 1.0)
end

@testset "Observation transforms equal manual transforms" begin
    rng = MersenneTwister(3)
    sim = 1 .+ 10 .* rand(rng, 2, 40)
    data = 1 .+ 10 .* rand(rng, 2, 40)
    data[1, 5] = NaN
    for (t, g) in ((:log, log), (:log1p, log1p), (:sqrt, sqrt),
                   (BoxCox(0.3), y -> (y^0.3 - 1) / 0.3), (BoxCox(0.0), log))
        gs, gd = g.(sim), g.(data)
        @test GaussianNLL([0.5, 2.0]; transform=t)(sim, data) ≈ GaussianNLL([0.5, 2.0])(gs, gd)
        @test ProfiledGaussianNLL(transform=t)(sim, data) ≈ ProfiledGaussianNLL()(gs, gd)
        @test ProfiledGaussianNLL(per_channel=true, transform=t)(sim, data) ≈
              ProfiledGaussianNLL(per_channel=true)(gs, gd)
    end
    # a value outside the domain makes the loss non-finite instead of being skipped
    bad = copy(sim); bad[2, 3] = -1.0
    @test !isfinite(ProfiledGaussianNLL(transform=:log)(bad, data))
    @test_throws ErrorException ProfiledGaussianNLL(transform=:exp)
end

@testset "ProfiledGaussianNLL formulas" begin
    sim = [1.0 2 3 4; 10 20 30 40]
    data = [1.5 2 2 4; 12 NaN 30 37]
    r1 = [0.5, 0, -1, 0]; r2 = [2.0, 0, -3]
    @test ProfiledGaussianNLL()(sim, data) ≈ 7 * log((sum(abs2, r1) + sum(abs2, r2)) / 7)
    @test ProfiledGaussianNLL(per_channel=true)(sim, data) ≈
          4 * log(sum(abs2, r1) / 4) + 3 * log(sum(abs2, r2) / 3)
    # backwards compatible default
    @test ProfiledGaussianNLL() == ProfiledGaussianNLL(per_channel=false, transform=:none)
end

@testset "Per-channel profiled σ matches GaussianNLL at σ̂ₖ" begin
    prob, sim, data = two_channel_problem(ProfiledGaussianNLL(per_channel=true))
    ref = refit_reference(prob; optimizer=OPT)
    R = sim(ref.best_params) .- data
    σhat = [sqrt(mean(abs2, R[k, :])) for k in 1:2]
    prob_known, _, _ = two_channel_problem(GaussianNLL(σhat))

    p1 = profile_parameter(prob, 2; options=OPTS, optimizer=OPT)
    p2 = profile_parameter(prob_known, 2; options=OPTS, optimizer=OPT)
    @test p1.best_value ≈ p2.best_value atol=1e-4
    # n·log(1 + x) ≤ n·x, so profiled-σ intervals are slightly wider (≈1% here)
    w1 = p1.ci_upper - p1.ci_lower
    w2 = p2.ci_upper - p2.ci_lower
    @test w1 ≥ w2 * (1 - 1e-3)
    @test w1 ≈ w2 rtol=0.03
end

@testset "Per-channel intervals do not depend on channel units" begin
    lossf = ProfiledGaussianNLL(per_channel=true)
    pa, _, _ = two_channel_problem(lossf; scale=1.0)
    pb, _, _ = two_channel_problem(lossf; scale=1000.0)
    a = profile_parameter(pa, 2; options=OPTS, optimizer=OPT)
    b = profile_parameter(pb, 2; options=OPTS, optimizer=OPT)
    @test a.ci_lower ≈ b.ci_lower rtol=1e-3
    @test a.ci_upper ≈ b.ci_upper rtol=1e-3

    # one shared σ is dominated by the rescaled channel, so the interval changes
    pc, _, _ = two_channel_problem(ProfiledGaussianNLL(); scale=1000.0)
    c = profile_parameter(pc, 2; options=OPTS, optimizer=OPT)
    @test abs((c.ci_upper - c.ci_lower) - (a.ci_upper - a.ci_lower)) >
          0.05 * (a.ci_upper - a.ci_lower)
end

@testset "Coverage of the profiled-σ χ² interval" begin
    # y ~ N(μ, σ²), σ unknown: Δ = n log(SSE(μ₀)/SSE(ȳ)) compared with χ²₁(0.95)
    rng = MersenneTwister(2026)
    loss = ProfiledGaussianNLL()
    n, reps, μ0 = 50, 2000, 3.0
    hits = 0
    for _ in 1:reps
        y = reshape(μ0 .+ 2.0 .* randn(rng, n), 1, :)
        Δ = loss(fill(μ0, 1, n), y) - loss(fill(mean(y), 1, n), y)
        hits += Δ <= chi2_threshold()
    end
    @test 0.93 <= hits / reps <= 0.965
end

@testset "Calibration trait and warning" begin
    @test chi2_calibrated(GaussianNLL(1.0)) === true
    @test chi2_calibrated(GaussianLogNLL(1.0)) === true
    @test chi2_calibrated(ProfiledGaussianNLL(per_channel=true)) === true
    @test chi2_calibrated(LaplaceLogLikelihood(1.0)) === false
    @test chi2_calibrated(CustomLoss(+)) === nothing
    @test chi2_calibrated(CustomLoss(+; chi2_calibrated=false)) === false
    @test chi2_calibrated((s, d) -> 0.0) === nothing
    @test_deprecated GaussianLogLikelihood(0.5)

    data = reshape(exp.(collect(0:0.1:3)), 1, :)
    mk(loss) = ODEChangepointPLEProblem(
        simulator = (θ, cps) -> reshape(exp.(θ[1] .* collect(0:0.1:3)), 1, :),
        data = data, loss_fn = loss, changepoints = Int[],
        best_params = [1.0], lb = [0.0], ub = [2.0],
        n_global = 1, n_segment_specific = 0)
    opts = ProfileOptions(samplesize=5, polish=false)

    empty!(BreakpointProfiles._CALIBRATION_WARNED)
    @test_logs (:warn, r"not a calibrated") match_mode=:any profile_parameter(
        mk(LaplaceLogLikelihood(0.1)), 1; options=opts, optimizer=OPT)
    # warned once per loss type
    @test_logs min_level=Base.CoreLogging.Warn profile_parameter(
        mk(LaplaceLogLikelihood(0.1)), 1; options=opts, optimizer=OPT)
    # no warning with an explicit margin or a calibrated loss
    empty!(BreakpointProfiles._CALIBRATION_WARNED)
    @test_logs min_level=Base.CoreLogging.Warn profile_parameter(
        mk(LaplaceLogLikelihood(0.1)), 1; options=opts, optimizer=OPT, delta=1.92)
    @test_logs min_level=Base.CoreLogging.Warn profile_parameter(
        mk(GaussianLogNLL(0.1)), 1; options=opts, optimizer=OPT)
end

@testset "Laplace losses" begin
    sim = [1.0 2 3 4; 10 20 30 40]
    data = [1.5 2 2 4; 12 NaN 30 37]
    a1 = [0.5, 0, 1, 0]; a2 = [2.0, 0, 3]
    @test LaplaceNLL([0.5, 2.0])(sim, data) ≈ 2 * sum(a1) / 0.5 + 2 * sum(a2) / 2.0
    @test ProfiledLaplaceNLL()(sim, data) ≈ 14 * log((sum(a1) + sum(a2)) / 7)
    @test ProfiledLaplaceNLL(per_channel=true)(sim, data) ≈
          8 * log(sum(a1) / 4) + 6 * log(sum(a2) / 3)
    @test chi2_calibrated(LaplaceNLL(1.0)) === true
    @test chi2_calibrated(ProfiledLaplaceNLL()) === true

    # twice the old -log L scale: LaplaceNLL differences = 2 × LaplaceLogLikelihood differences
    s2, d2 = exp.([1.0 2.0 3.0]), exp.([1.2 1.7 3.4])
    old = LaplaceLogLikelihood(0.3)
    new = LaplaceNLL(0.3; transform=:log)
    @test new(s2, d2) - new(d2, d2) ≈ 2 * (old(s2, d2) - old(d2, d2))

    # transforms and unit invariance of the per-channel profiled form
    rng = MersenneTwister(5)
    S = 1 .+ 10 .* rand(rng, 2, 30); D = 1 .+ 10 .* rand(rng, 2, 30)
    @test ProfiledLaplaceNLL(transform=:sqrt)(S, D) ≈ ProfiledLaplaceNLL()(sqrt.(S), sqrt.(D))
    S2, D2 = copy(S), copy(D); S2[2, :] .*= 1000; D2[2, :] .*= 1000
    S3 = S .+ 0.1 .* randn(rng, 2, 30); S4 = copy(S3); S4[2, :] .*= 1000
    pl = ProfiledLaplaceNLL(per_channel=true)
    @test pl(S4, D2) - pl(S2, D2) ≈ pl(S3, D) - pl(S, D)

    # coverage: y ~ μ + Laplace(b), b unknown; LAD estimate is the median
    rng = MersenneTwister(2027)
    n, reps, μ0 = 200, 2000, 3.0
    hits = 0
    for _ in 1:reps
        y = reshape(μ0 .+ 0.7 .* log.(rand(rng, n)) .* rand(rng, (-1, 1), n), 1, :)
        Δ = pl(fill(μ0, 1, n), y) - pl(fill(median(y), 1, n), y)
        hits += Δ <= chi2_threshold()
    end
    @test 0.93 <= hits / reps <= 0.965
end

@testset "Calibration warning in changepoint profiles" begin
    tt = collect(0.0:40.0)
    simf(θ, cps) = reshape([t < cps[1] ? θ[1] + θ[2] * t : θ[1] + θ[2] * cps[1] + θ[3] * (t - cps[1])
                            for t in tt], 1, :)
    data = simf([5.0, 0.2, 0.6], [20])
    mk(loss) = ODEChangepointPLEProblem(
        simulator = simf, data = data, loss_fn = loss, changepoints = [20],
        best_params = [5.0, 0.2, 0.6], lb = [0.0, 0.0, 0.0], ub = [10.0, 1.0, 1.0],
        n_global = 1, n_segment_specific = 1)
    empty!(BreakpointProfiles._CALIBRATION_WARNED)
    @test_logs (:warn, r"not a calibrated") match_mode=:any profile_changepoint(
        mk(LaplaceLogLikelihood(0.1)), 1; window=2, min_seg=5, optimizer=OPT, polish=false)
    @test_logs min_level=Base.CoreLogging.Warn profile_changepoint(
        mk(ProfiledLaplaceNLL()), 1; window=2, min_seg=5, optimizer=OPT, polish=false)
end
