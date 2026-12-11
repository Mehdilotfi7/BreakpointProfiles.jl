# BreakpointProfiles.jl

[![CI](https://github.com/Mehdilotfi7/BreakpointProfiles.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/Mehdilotfi7/BreakpointProfiles.jl/actions/workflows/CI.yml)
[![Coverage](https://codecov.io/gh/Mehdilotfi7/BreakpointProfiles.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/Mehdilotfi7/BreakpointProfiles.jl)
[![Documentation](https://img.shields.io/badge/docs-stable-blue.svg)](https://mehdilotfi7.github.io/BreakpointProfiles.jl/)

<p align="center">
  <img src="docs/icons/breakpointprofile_icon.png" alt="BreakpointProfiles.jl logo" width="220">
</p>

[Full documentation is available here](https://mehdilotfi7.github.io/BreakpointProfiles.jl/).

Profile-likelihood-based uncertainty quantification for ordinary differential equation (ODE) models with fixed changepoints.

This package is designed to be used **after** a changepoint-detection step (for example with [Mica.jl](https://github.com/Mehdilotfi7/Mica.jl)), once the number and locations of changepoints have been determined. `BreakpointProfiles.jl` then quantifies the uncertainty around the fitted parameters and the detected changepoint locations via profile-likelihood methods.

The adaptive profile-likelihood engine and the confidence-interval extraction in this package were inspired by and validated against the Data2Dynamics (D2D) MATLAB profile-likelihood (Raue et al., *Bioinformatics* 2015; Raue et al., *PLOS ONE* 2013). Users familiar with D2D will recognise the D2D-style adaptive outward stepping, warm-start re-optimisation, and jump-smoothing strategy.

[ProfileLikelihood.jl](https://github.com/DanielVandH/ProfileLikelihood.jl) provides general profile-likelihood analysis for model parameters. BreakpointProfiles.jl complements it with discrete changepoint-location profiles, joint profiling in which changepoints are re-optimized as nuisance parameters, and a common API for baseline, conditional, and changepoint-aware analyses.

## Installation

Install the package from the Julia General registry:

```julia
using Pkg
Pkg.add("BreakpointProfiles")
```

Or clone the repository and develop it locally:

```julia
using Pkg
Pkg.develop(path="path/to/BreakpointProfiles.jl")
```

## Quick start

```julia
using BreakpointProfiles

# Build a problem from a previously fitted changepoint model
# (see examples/baseline_and_changepoint.jl for a complete workflow)
prob = ODEChangepointPLEProblem(
    objective = (params, cps) -> my_loss(params, cps),
    data = my_data,
    loss_fn = my_loss,
    changepoints = [50, 100],
    best_params = best_fit,
    best_loss = best_loss,
    lb = lb,
    ub = ub,
    n_global = n_global,
    n_segment_specific = n_segment_specific
)

# Conditional profile-likelihood for a parameter (changepoints fixed)
prof = profile_parameter(prob, 1)

# Joint profile-likelihood for a parameter (changepoints re-optimised)
joint_prof = profile_parameter_joint(prob, 1)

# Profile a changepoint location
cp_prof = profile_changepoint(prob, 1; window=7)

# Summarise
summary = ple_summary([prof])
```

## Examples

The `examples/` folder contains runnable scripts (run from the repository
root; they use Plots.jl for the figures). Both examples are described in full
in the documentation.

- `baseline_and_changepoint.jl`: two ODE models with exact solutions,
  `ẋ = a` without a changepoint and `ẋ = a(t)` with one changepoint;
  baseline, conditional, changepoint and joint profiles, compared with values
  derived by hand on the
  [Analytical examples](https://mehdilotfi7.github.io/BreakpointProfiles.jl/dev/analytical_examples/)
  page. It also regenerates those figures.
- `sir_changepoints.jl`: nonlinear SIR model in numbers of people with two
  changepoints in the transmission rate and noisy, log-normal observations;
  reference fit, conditional profiles with extension beyond the bounds,
  changepoint profiles and joint profiles (coordinate search).
- `sir_baseline.jl`: the same SIR model without changepoints, profiled with
  `BaselinePLEProblem`.

The SIR results and figures are written to `examples/sir_output/` and
described on the
[SIR example](https://mehdilotfi7.github.io/BreakpointProfiles.jl/dev/sir_example/)
page; they reproduce the nonlinear example of the application note.

```bash
julia --project=. examples/baseline_and_changepoint.jl
julia --project=. -t 16 examples/sir_changepoints.jl
julia --project=. -t 16 examples/sir_baseline.jl
```

## Baseline profile likelihood without changepoints

Use `BaselinePLEProblem` when the model has no changepoints or when you want a
baseline profile before introducing a changepoint model. It uses the same
adaptive D2D-style profiler, optimizers, confidence-interval extraction, and
reporting as the changepoint-aware API.

```julia
objective = p -> (p[1] - 3.0)^2 + (p[2] - 5.0)^2

baseline = BaselinePLEProblem(
    objective = objective,
    best_params = [3.0, 5.0],
    best_loss = 0.0,
    lb = [-10.0, -10.0],
    ub = [10.0, 10.0],
    param_names = ["x", "y"]
)

baseline_profile = profile_parameter(baseline, 1)
baseline_profiles = profile_all_parameters(baseline)
```

## Parallel computation

Start Julia with the desired number of worker threads:

```bash
julia --threads=auto
```

or set `JULIA_NUM_THREADS` before launching Julia. The package parallelizes
independent work at two levels:

- **Across profiles:** `profile_all_parameters` evaluates independent parameter
  profiles on Julia threads when the selected inner optimizer is serial.
  `profile_all_parameters_joint` provides the same option for joint profiles.
  For large models, independent parameters can also be assigned to separate
  cluster jobs, such as SLURM array tasks.
- **Within a profile:** compatible population-based optimizers can evaluate
  their populations on threads. During joint profiling, the discrete
  changepoint grid can also be evaluated in parallel with
  `parallelize_grid=true`.

Avoid nested parallelism that oversubscribes the CPU. When the inner optimizer
uses threads, the batch drivers process profiles serially so that each inner
optimization can use the available workers. For joint profiling,
`parallel_over_parameters=true` disables grid-level threading inside each
profile; setting it to `false` allows the CP grid to use threads instead.

For cluster workflows, write each profile's results to a separate output file
and combine them after all jobs finish. Parallelism changes runtime, not the
profiling method or confidence threshold.

## Features

- **Baseline profile likelihood** for models without changepoints.
- **Conditional profile likelihood** for continuous parameters (changepoints fixed).
- **Joint profile likelihood** for continuous parameters (changepoints treated as discrete nuisance variables and re-optimised).
- **Changepoint-location profiling** with re-optimisation of all other parameters.
- D2D-style adaptive stepping (path extrapolation, trial-step control,
  jump smoothing) with bisection refinement of every threshold crossing.
- Multiple optimiser backends: GA (Evolutionary.jl), differential evolution (Metaheuristics.jl), LBFGS (Optim.jl), BOBYQA (NLopt.jl), and multi-start/hybrid pipelines.
- Likelihood options: Gaussian (L2), Laplace (L1), log-scale, and custom losses.
- Identifiability assessment and confidence-interval extraction.
- **Profile extension** beyond the parameter bounds (`extend_profile`,
  `extend_profiles`) to check whether intervals that are open at a bound close
  further out, without recomputing the existing profile.
- CSV/DataFrame export, Markdown reports, and plotting utilities.

## Losses and thresholds

The default margin `delta = 3.8415` (χ²₁, 95%) is valid only if the loss is
`-2 log L` of a correctly specified observation model. See the documentation
page "Choosing a loss and threshold" for derivations.

- `GaussianNLL(σ)`: Gaussian errors with known per-channel σ,
  `Σ ((sim - data)/σ)²`.
- `ProfiledGaussianNLL()`: Gaussian errors with one unknown σ profiled out,
  `N log(RSS/N)`. With `per_channel=true`, one σ per channel,
  `Σ_k n_k log(RSS_k/n_k)`; intervals then do not depend on channel units.
- `transform = :log`, `:log1p`, `:sqrt` or `BoxCox(λ)` in these losses
  puts the noise model on a transformed scale. `GaussianLogNLL(σ)` is the older
  known-σ log-scale loss (`GaussianLogLikelihood` is deprecated).
- **Raw RSS** equals `-2 log L` only if σ = 1; otherwise intervals are wrong
  by a factor σ. Use `ProfiledGaussianNLL` instead.
- `LaplaceNLL(b)` and `ProfiledLaplaceNLL(; per_channel)`: Laplace (L1) errors,
  `2 Σ |sim - data|/b` and `2N log(SAE/N)`, with the same transforms.
- **`LaplaceLogLikelihood(b)`** returns `-log L`, half the `-2 log L`; with the
  correct `b` use `delta = 3.8415/2`.
- Other losses need a user-supplied `delta` or `threshold`.
  `chi2_calibrated(loss)` reports whether a built-in loss is on the `-2 log L`
  scale, and profiling a loss known not to be warns once.
- `chi2_threshold(df, level)` returns any χ² quantile, e.g. `df = p` for
  simultaneous intervals.

The threshold is `reference_loss + delta`. By default the reference fit is
re-optimized before profiling (`ProfileOptions(refit_reference=true)`), so if
the changepoints were detected with a different loss, the parameters are
re-estimated under the profiling likelihood first. If a profile finds a better
optimum, the reference is replaced and all profiles are recomputed
(`allow_better_optimum=true`).

## Profiling options

`ProfileOptions` has 16 settings that control the adaptive stepping
(`samplesize`, `rel_step_increase`, `step_factor`, `min_step_factor`,
`max_step_factor`, `stop_margin_factor`, `max_trial_redos`), reliability
(`polish`, `smooth_jumps`, `jump_tol`, `refit_reference`,
`allow_better_optimum`, `max_reference_updates`, `better_optimum_tol`) and
interval precision (`refine_ci`, `ci_refine_iters`). Their effects on the
profiles and on the runtime are explained on the
[Profiling options](https://mehdilotfi7.github.io/BreakpointProfiles.jl/dev/profiling_options/)
documentation page. Step sizes are fractions of the parameter range, so the
same settings work for parameters on different scales.

## Extending profiles beyond the bounds

A profile that reaches a bound below the threshold is reported as
non-identifiable, although the bound may simply be too tight.
`extend_profile` continues it beyond the bound — on the `:left`, `:right` or
`:both` sides, by relative amounts — keeping every point already computed:

```julia
extended = extend_profiles(prob, profiles; left=0.5, right=0.5)  # +50 % of the range
df = extension_summary(profiles, extended)
count(df.identifiable_after .& .!df.identifiable_before)  # newly identifiable
```

`mode=:range` (default) extends by a fraction of the parameter range,
`mode=:relative` by a fraction of the bound value (multiplicative, for positive
parameters). Only the profiled parameter leaves its bounds; all other
parameters keep theirs.

## Changepoints in the generic ODE path

When `ode_function` is used instead of `objective`, segment `j` is integrated
with `p = [θ_global; θ_segment_j]` (the `n_global` global parameters followed
by the `n_segment_specific` parameters of that segment) and the state is
carried over continuously at each changepoint. The right-hand side therefore
never needs to know the changepoint locations, and moving a changepoint
changes the dynamics.

## Changepoint uncertainty

- `profile_changepoint` / `profile_all_changepoints`: discrete profile of one
  changepoint location (`window`, `min_seg`).
- `cp_confidence_set`: all locations below the threshold, the contiguous
  component around the minimum, secondary components, and whether the set is
  censored by the profiling window (`identifiable == false` in that case).
- `profile_parameter_joint`: the changepoints are profiled out over the fixed
  search set `CPSearchSpace(detected, window, n_obs; step, min_seg)`, either
  exhaustively (`cp_search=:grid`) or by coordinate search
  (`cp_search=:local`, for many changepoints). Admissible secondary
  changepoint configurations are tracked, so disconnected confidence regions
  are reported (`profile_confidence_intervals`).

The χ²₁ calibration of changepoint-location sets is heuristic because a
discrete changepoint location is a non-regular parameter; in simulation
studies it gives close to nominal coverage, but a parametric bootstrap is the
rigorous alternative.


## Citation

If you use this package in research, please cite the MICA paper.

## License

MIT
