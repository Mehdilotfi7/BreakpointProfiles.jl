"""    AbstractLikelihood

Abstract supertype for built-in likelihood / loss callables."""
abstract type AbstractLikelihood end

# =============================================================================
# Observation transforms
# =============================================================================

"""    AbstractObsTransform

Transformation `g` applied to both simulation and data before the residual
`g(sim) - g(data)` is formed. See [`BoxCox`](@ref) and the `transform` keyword
of [`GaussianNLL`](@ref) and [`ProfiledGaussianNLL`](@ref)."""
abstract type AbstractObsTransform end

struct IdentityTransform <: AbstractObsTransform end
struct LogTransform <: AbstractObsTransform end
struct Log1pTransform <: AbstractObsTransform end
struct SqrtTransform <: AbstractObsTransform end

"""
    BoxCox(λ)

Box-Cox transform `(y^λ - 1) / λ`, and `log(y)` for `λ = 0`. Defined for `y > 0`."""
struct BoxCox <: AbstractObsTransform
    lambda::Float64
end

_apply(::IdentityTransform, x) = x
_apply(::LogTransform, x) = x > 0 ? log(x) : NaN
_apply(::Log1pTransform, x) = x > -1 ? log1p(x) : NaN
_apply(::SqrtTransform, x) = x >= 0 ? sqrt(x) : NaN
_apply(t::BoxCox, x) = x > 0 ? (t.lambda == 0 ? log(x) : (x^t.lambda - 1) / t.lambda) : NaN

_obs_transform(t::AbstractObsTransform) = t
function _obs_transform(s::Symbol)
    s === :none  && return IdentityTransform()
    s === :log   && return LogTransform()
    s === :log1p && return Log1pTransform()
    s === :sqrt  && return SqrtTransform()
    error("Unknown transform :$s; use :none, :log, :log1p, :sqrt, or BoxCox(λ)")
end

_transform_name(::IdentityTransform) = "none"
_transform_name(::LogTransform) = "log"
_transform_name(::Log1pTransform) = "log1p"
_transform_name(::SqrtTransform) = "sqrt"
_transform_name(t::BoxCox) = "BoxCox($(t.lambda))"

# Residual of one observation, or `nothing` if the observation is missing (NaN).
# A residual that cannot be transformed (e.g. log of a non-positive value) is NaN
# and makes the loss non-finite, which `evaluate_loss` maps to `Inf`.
@inline function _residual(t::AbstractObsTransform, s, d)
    isnan(d) && return nothing
    return _apply(t, s) - _apply(t, d)
end

# =============================================================================
# χ² calibration
# =============================================================================

"""
    chi2_calibrated(loss) -> Union{Bool,Nothing}

Whether `loss` is a `-2 log L` of a fully specified observation model, so that
differences of profile losses can be compared with χ² quantiles (Wilks'
theorem). `true` for the Gaussian likelihoods of this package, `false` for
losses on a different scale, and `nothing` when unknown (plain functions,
`CustomLoss` without a declaration). Profiling functions warn once when a loss
with `chi2_calibrated(loss) == false` is profiled with the default threshold."""
chi2_calibrated(::Any) = nothing

const _CALIBRATION_WARNED = Set{DataType}()

# Warn once per loss type when the default χ² margin is used with a loss that
# is known not to be on the -2 log L scale. Only `loss_fn` is checked, and only
# when no `objective` overrides it.
function _check_calibration(prob, threshold, delta)
    (threshold === nothing && delta === nothing) || return nothing
    prob.objective === nothing || return nothing
    loss = prob.loss_fn
    if chi2_calibrated(loss) === false && !(typeof(loss) in _CALIBRATION_WARNED)
        push!(_CALIBRATION_WARNED, typeof(loss))
        @warn "The loss $(typeof(loss)) is not a calibrated -2 log-likelihood, so the default " *
              "χ² threshold ($(CHISQ_95)) does not give 95% intervals. Pass `delta` or " *
              "`threshold` (for changepoint profiles, to `cp_confidence_set`), or use a " *
              "Gaussian or Laplace likelihood (see the docs page " *
              "\"Choosing a loss and threshold\")."
    end
    return nothing
end

"""
    log_transform(data; threshold=1)

Return `log(max(data, threshold))`.  Useful for epidemiological data with zeros."""
function log_transform(data; threshold=1.0)
    return [v >= threshold ? log(v) : log(threshold) for v in data]
end

"""
    GaussianLogLikelihood

Deprecated: use [`GaussianLogNLL`](@ref), which gives the same intervals (it
omits the constant term). Negative Gaussian log-likelihood on log-transformed
observations on the `-2 log L` scale, including the constant
`2n log(σ√(2π))`, for a vector of observations."""
struct GaussianLogLikelihood <: AbstractLikelihood
    sigma::Float64
    function GaussianLogLikelihood(sigma::Real)
        Base.depwarn("`GaussianLogLikelihood` is deprecated, use `GaussianLogNLL` instead.",
                     :GaussianLogLikelihood)
        return new(Float64(sigma))
    end
end
GaussianLogLikelihood() = GaussianLogLikelihood(1.0)
chi2_calibrated(::GaussianLogLikelihood) = true

function (ll::GaussianLogLikelihood)(sim, data)
    n = length(data)
    r = log_transform(sim) .- log_transform(data)
    return sum(x -> x^2 / ll.sigma^2, r) + 2 * n * log(ll.sigma * sqrt(2π))
end

"""
    LaplaceLogLikelihood(b=1)

Laplace (L1) loss on log-transformed observations, returned as the negative
log-likelihood `-log L = Σ |r| / b + n log(2b)` with scale `b`.

This is **not** on the `-2 log L` scale, so the default χ² threshold gives
intervals that are too wide (`chi2_calibrated` returns `false`, and profiling
with the default threshold warns). For Laplace noise with the correct scale
`b`, twice this loss is a `-2 log L` and the χ²₁ threshold applies
asymptotically; with this loss that corresponds to `delta = 3.8415 / 2`. If `b`
is not known, use [`ProfiledLaplaceNLL`](@ref). For new code, [`LaplaceNLL`](@ref)
returns the `-2 log L` directly; this loss is kept for compatibility (it also
clamps values below 1 before taking logs)."""
struct LaplaceLogLikelihood <: AbstractLikelihood
    sigma::Float64
end
LaplaceLogLikelihood() = LaplaceLogLikelihood(1.0)
chi2_calibrated(::LaplaceLogLikelihood) = false

function (ll::LaplaceLogLikelihood)(sim, data)
    n = length(data)
    r = log_transform(sim) .- log_transform(data)
    return sum(x -> abs(x) / ll.sigma, r) + n * log(2 * ll.sigma)
end

"""
    CustomLoss(f; chi2_calibrated=nothing)

Wrap an arbitrary user-provided loss function `f(sim, data)`. Set
`chi2_calibrated=true` if `f` returns a `-2 log L`, or `false` if it does not;
with `false`, profiling with the default χ² threshold warns."""
struct CustomLoss{F} <: AbstractLikelihood
    f::F
    calibrated::Union{Bool,Nothing}
end
CustomLoss(f; chi2_calibrated::Union{Bool,Nothing}=nothing) = CustomLoss(f, chi2_calibrated)
chi2_calibrated(c::CustomLoss) = c.calibrated

function (c::CustomLoss)(sim, data)
    return c.f(sim, data)
end

"""
    GaussianNLL(σ; transform=:none)

Gaussian negative log-likelihood with known noise standard deviation, on the
`-2 log L` scale (constants omitted):

    Σ_k Σ_t ((g(sim_k(t)) - g(data_k(t))) / σ_k)²

`σ` may be a scalar or one value per data channel, given on the scale of the
transformed data. `transform` selects `g`: `:none` (default), `:log`, `:log1p`,
`:sqrt`, or `BoxCox(λ)`. Missing observations (`NaN`) are skipped. With the
correct σ the χ²₁ threshold 3.8415 gives approximate 95% intervals.

The Jacobian of `g` is omitted: it does not depend on the parameters and
cancels in profile differences. It matters only when comparing likelihoods
under different transforms."""
struct GaussianNLL{T<:AbstractObsTransform} <: AbstractLikelihood
    sigma_per_channel::Vector{Float64}
    transform::T
end
GaussianNLL(σ::AbstractVector{<:Real}; transform=:none) =
    GaussianNLL(collect(Float64, σ), _obs_transform(transform))
GaussianNLL(σ::Real; transform=:none) = GaussianNLL(Float64[σ]; transform=transform)
chi2_calibrated(::GaussianNLL) = true

function (ll::GaussianNLL)(sim, data)
    nch = size(data, 1)
    total = 0.0
    for k in 1:nch
        σ = ll.sigma_per_channel[min(k, length(ll.sigma_per_channel))]
        inv_σ2 = 1.0 / (σ * σ)
        for t in 1:size(data, 2)
            r = _residual(ll.transform, sim[k, t], data[k, t])
            r === nothing && continue
            total += r * r * inv_σ2
        end
    end
    return total
end

"""
    ProfiledGaussianNLL(; per_channel=false, transform=:none)

Gaussian `-2 log L` with the unknown noise variance profiled out analytically
(constants omitted).

- `per_channel=false`: one σ for all channels, `N · log(RSS / N)`, where `RSS`
  is the residual sum of squares over all non-missing observations and `N`
  their number.
- `per_channel=true`: one σ_k per channel (data row),
  `Σ_k n_k · log(RSS_k / n_k)`. Use this when channels have different units or
  noise levels; the intervals do not change when a channel is rescaled.

`transform` is applied to simulation and data as in [`GaussianNLL`](@ref).
Missing observations (`NaN`) are skipped. The χ²₁ threshold applies to
differences of this loss (likelihood-ratio statistic with σ as a nuisance
parameter); coverage is close to nominal once each channel has about 30 or more
observations and somewhat below nominal for fewer."""
struct ProfiledGaussianNLL{T<:AbstractObsTransform} <: AbstractLikelihood
    per_channel::Bool
    transform::T
end
ProfiledGaussianNLL(; per_channel::Bool=false, transform=:none) =
    ProfiledGaussianNLL(per_channel, _obs_transform(transform))
chi2_calibrated(::ProfiledGaussianNLL) = true

function (ll::ProfiledGaussianNLL)(sim, data)
    total = 0.0
    rss_all = 0.0
    n_all = 0
    for k in 1:size(data, 1)
        rss = 0.0
        n = 0
        for t in 1:size(data, 2)
            r = _residual(ll.transform, sim[k, t], data[k, t])
            r === nothing && continue
            rss += r * r
            n += 1
        end
        if ll.per_channel
            n > 0 && (total += n * log(max(rss, floatmin(Float64)) / n))
        else
            rss_all += rss
            n_all += n
        end
    end
    ll.per_channel && return total
    n_all == 0 && return 0.0
    return n_all * log(max(rss_all, floatmin(Float64)) / n_all)
end

"""
    LaplaceNLL(b; transform=:none)

Laplace (absolute-error, L1) negative log-likelihood with known scale `b`, on
the `-2 log L` scale (constants omitted):

    Σ_k Σ_t 2 |g(sim_k(t)) - g(data_k(t))| / b_k

for noise with density `exp(-|r|/b) / (2b)`. `b` may be a scalar or one value
per data channel, on the scale of the transformed data; `transform` is as in
[`GaussianNLL`](@ref). Missing observations (`NaN`) are skipped. With the
correct `b` the χ²₁ threshold 3.8415 gives approximate 95% intervals."""
struct LaplaceNLL{T<:AbstractObsTransform} <: AbstractLikelihood
    scale_per_channel::Vector{Float64}
    transform::T
end
LaplaceNLL(b::AbstractVector{<:Real}; transform=:none) =
    LaplaceNLL(collect(Float64, b), _obs_transform(transform))
LaplaceNLL(b::Real; transform=:none) = LaplaceNLL(Float64[b]; transform=transform)
chi2_calibrated(::LaplaceNLL) = true

function (ll::LaplaceNLL)(sim, data)
    total = 0.0
    for k in 1:size(data, 1)
        b = ll.scale_per_channel[min(k, length(ll.scale_per_channel))]
        for t in 1:size(data, 2)
            r = _residual(ll.transform, sim[k, t], data[k, t])
            r === nothing && continue
            total += 2 * abs(r) / b
        end
    end
    return total
end

"""
    ProfiledLaplaceNLL(; per_channel=false, transform=:none)

Laplace `-2 log L` with the unknown scale profiled out analytically
(`b̂ = SAE / n`, constants omitted):

- `per_channel=false`: one scale for all channels, `2N · log(SAE / N)`, where
  `SAE` is the sum of absolute residuals over all non-missing observations and
  `N` their number.
- `per_channel=true`: one scale per channel, `Σ_k 2n_k · log(SAE_k / n_k)`;
  the intervals do not change when a channel is rescaled.

`transform` is as in [`GaussianNLL`](@ref). The χ²₁ threshold applies to
differences of this loss; in simulations coverage of 95% intervals was 93–95%
at 50 observations and 95% from about 200."""
struct ProfiledLaplaceNLL{T<:AbstractObsTransform} <: AbstractLikelihood
    per_channel::Bool
    transform::T
end
ProfiledLaplaceNLL(; per_channel::Bool=false, transform=:none) =
    ProfiledLaplaceNLL(per_channel, _obs_transform(transform))
chi2_calibrated(::ProfiledLaplaceNLL) = true

function (ll::ProfiledLaplaceNLL)(sim, data)
    total = 0.0
    sae_all = 0.0
    n_all = 0
    for k in 1:size(data, 1)
        sae = 0.0
        n = 0
        for t in 1:size(data, 2)
            r = _residual(ll.transform, sim[k, t], data[k, t])
            r === nothing && continue
            sae += abs(r)
            n += 1
        end
        if ll.per_channel
            n > 0 && (total += 2n * log(max(sae, floatmin(Float64)) / n))
        else
            sae_all += sae
            n_all += n
        end
    end
    ll.per_channel && return total
    n_all == 0 && return 0.0
    return 2n_all * log(max(sae_all, floatmin(Float64)) / n_all)
end

"""
    GaussianLogNLL

Gaussian negative log-likelihood on log-transformed multi-channel data, scaled
to the `-2 log L` scale used by profile-likelihood methods (e.g. Data2Dynamics).

Each observed channel `k` is assumed to follow:

    log(obs_k(t)) ~ N(log(sim_k(t)), σ_k²)

so the contribution is:

    Σ_k Σ_t ((log(sim_k(t)) - log(obs_k(t))) / σ_k)²

Constant terms `2n * log(σ_k √(2π))` are omitted because they do not depend on
the model parameters and thus do not affect the profile shape.

This formulation makes the χ² threshold of 3.8415 valid for approximate 95%
profile-likelihood confidence intervals (Wilks' theorem).
"""
struct GaussianLogNLL <: AbstractLikelihood
    sigma_per_channel::Vector{Float64}
end

"""
    GaussianLogNLL(σ::Real)

Convenience: single σ applied to all channels.
"""
GaussianLogNLL(σ::Real) = GaussianLogNLL(Float64[σ])
chi2_calibrated(::GaussianLogNLL) = true

function (ll::GaussianLogNLL)(sim, data)
    nch = size(data, 1)
    total = 0.0
    for k in 1:nch
        σ = ll.sigma_per_channel[min(k, length(ll.sigma_per_channel))]
        inv_σ2 = 1.0 / (σ * σ)
        for t in 1:size(data, 2)
            s = max(sim[k, t], 1.0)
            d = max(data[k, t], 1.0)
            r = log(s) - log(d)
            total += r * r * inv_σ2
        end
    end
    return total
end

"""
    estimate_channel_sigma(sim, data; data_indices=nothing)

Estimate per-channel σ from the residuals between `sim` and `data` on log scale.

If `data_indices` is provided (e.g. `[5, 6, 7, 9, 11]` when only some
simulated states are observed), it maps data rows to simulation rows.  Otherwise a 1:1 mapping is assumed
(data and sim have the same number of rows).

Returns a `Vector{Float64}` of length `size(data, 1)`.
"""
function estimate_channel_sigma(sim, data; data_indices=nothing)
    nch = size(data, 1)
    sigmas = Float64[]
    for k in 1:nch
        r = if data_indices !== nothing
            log_transform(sim[data_indices[k], :]) .- log_transform(data[k, :])
        else
            log_transform(sim[k, :]) .- log_transform(data[k, :])
        end
        push!(sigmas, max(std(r), 1e-6))
    end
    return sigmas
end

"""
    chi2_threshold(df=1, level=0.95)

Return the `level` quantile of the χ² distribution with `df` degrees of freedom.

`chi2_threshold()` is 3.8414588, the margin for pointwise 95% profile-likelihood
intervals. Use `df = 1` for one profiled parameter (pointwise intervals) and
`df = p` for simultaneous intervals over `p` parameters."""
function chi2_threshold(df::Integer=1, level::Real=0.95)
    df >= 1 || throw(ArgumentError("df must be ≥ 1, got $df"))
    0 < level < 1 || throw(ArgumentError("level must lie in (0, 1), got $level"))
    df == 1 && level == 0.95 && return CHISQ_95
    df == 2 && return -2 * log1p(-Float64(level))
    return 2 * first(gamma_inc_inv(df / 2, Float64(level), 1 - Float64(level)))
end

"""
    evaluate_loss(prob::ODEChangepointPLEProblem, params[, cps])

Evaluate the loss for `params` at the changepoint vector `cps` (default:
`prob.changepoints`) using the problem's objective, simulator, or generic ODE
solver, in that order of priority. Non-finite results are mapped to `Inf`."""
evaluate_loss(prob::ODEChangepointPLEProblem, params::AbstractVector) =
    evaluate_loss(prob, params, prob.changepoints)

function evaluate_loss(prob::ODEChangepointPLEProblem, params::AbstractVector, cps::AbstractVector{<:Integer})
    θ = collect(Float64, params)
    c = collect(Int, cps)
    loss = if prob.objective !== nothing
        prob.objective(θ, c)
    elseif prob.simulator !== nothing
        sim = prob.simulator(θ, c)
        prob.loss_fn(sim, prob.data)
    elseif prob.ode_function !== nothing
        sim = solve_segments(prob, θ, c)
        any(isnan, sim) ? Inf : prob.loss_fn(sim, prob.data)
    else
        error("ODEChangepointPLEProblem has no objective, simulator, or ode_function")
    end
    return isfinite(loss) ? Float64(loss) : Inf
end

"""
    segment_parameters(prob, params, j)

Return the parameter vector `[θ_global; θ_segment_j]` passed to the ODE
right-hand side inside segment `j` (1-based)."""
function segment_parameters(prob::ODEChangepointPLEProblem, params::AbstractVector, j::Int)
    ng, ns = prob.n_global, prob.n_segment_specific
    ns == 0 && return collect(Float64, params[1:ng])
    return vcat(params[1:ng], params[(ng + (j - 1) * ns + 1):(ng + j * ns)])
end

"""
    solve_segments(prob, params[, cps])

Integrate `prob.ode_function` piecewise between the changepoints. Segment `j`
(the interval between the `(j-1)`-th and `j`-th changepoint) is integrated with
`segment_parameters(prob, params, j)`, and the state is carried over
continuously across each changepoint. Returns a `states × time` matrix sampled
at integer time steps on `prob.tspan`."""
function solve_segments(prob, params, cps::AbstractVector{<:Integer}=prob.changepoints)
    t0, tf = prob.tspan
    cps_all = sort(Float64.(collect(cps)))
    n_cols = Int(ceil(tf - t0)) + 1
    nan_out = fill(NaN, length(prob.u0), n_cols)

    u0 = copy(prob.u0)
    t_start = t0
    parts = Matrix{Float64}[]

    for cp in cps_all
        t0 < cp < tf || continue
        j = 1 + count(<=(t_start), cps_all)
        sol = _solve_segment(prob, u0, (t_start, cp), segment_parameters(prob, params, j))
        any(isnan, sol) && return nan_out
        if size(sol, 2) > 1
            push!(parts, sol[:, 1:end-1])
        end
        u0 = sol[:, end]
        t_start = cp
    end

    j = 1 + count(<=(t_start), cps_all)
    sol = _solve_segment(prob, u0, (t_start, tf), segment_parameters(prob, params, j))
    any(isnan, sol) && return nan_out
    push!(parts, sol)

    return reduce(hcat, parts)
end

function _solve_segment(prob, u0, tspan, p)
    ode_prob = ODEProblem(prob.ode_function, u0, tspan, p)
    expected = Int(ceil(tspan[2] - tspan[1])) + 1
    sol = try
        solve(
            ode_prob, Tsit5(),
            saveat = 1.0,
            abstol = 1e-8,
            reltol = 1e-6,
            isoutofdomain = (u, p, t) -> any(x -> x < 0, u),
            verbose = false
        )
    catch
        return fill(NaN, length(u0), expected)
    end
    mat = hcat(sol.u...)
    if any(isnan, mat) || size(mat, 2) != expected
        return fill(NaN, length(u0), expected)
    end
    return mat
end
