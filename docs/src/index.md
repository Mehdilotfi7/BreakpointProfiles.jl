# BreakpointProfiles.jl

Profile-likelihood-based uncertainty quantification for ordinary differential
equation (ODE) models with fixed changepoints.

## Overview

`BreakpointProfiles.jl` provides a small, reusable Julia package for
profiling the likelihood of parameters and changepoint locations in ODE models
whose changepoints are treated as known.  It was originally written to support
the uncertainty analysis in the MICA project, but is designed to be generic.
Compared with [ProfileLikelihood.jl](https://github.com/DanielVandH/ProfileLikelihood.jl),
its distinguishing feature is changepoint-aware profiling, including discrete
changepoint-location profiles and joint profiles that re-optimize changepoints
as nuisance parameters.

The package can work with any model that exposes one of the following:

* an objective function `(params, changepoints) -> loss`;
* a simulator `(params, changepoints) -> simulation_matrix` plus a loss function;
* a plain ODE right-hand side `(du, u, p, t)` plus initial condition and time span;
  inside segment `j` the solver passes `p = [θ_global; θ_segment_j]`.

## Installation

Install the package from the Julia General registry:

```julia
using Pkg
Pkg.add("BreakpointProfiles")
```

## Quick start

```julia
using BreakpointProfiles

# Build a problem (objective, simulator, or ODE-based)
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

# Conditional profile-likelihood for the first parameter
prof = profile_parameter(prob, 1)

# Joint profile-likelihood for the first parameter
joint_prof = profile_parameter_joint(prob, 1)

# Profile a changepoint location
cp_prof = profile_changepoint(prob, 1; window=7)

# Summarise and export
summary_df = ple_summary([prof])
write_profiles("ple_results.csv", [prof])
```

## Key features

* Baseline profile-likelihood for models without changepoints.
* Conditional and joint profile-likelihood for continuous parameters.
* Changepoint-location profiling by re-optimisation of all other parameters.
* Adaptive or fixed profile-likelihood grids with automatic bound handling.
* Multiple optimiser backends: Evolutionary (GA), Metaheuristics (DE), Optim (LBFGS), NLopt (BOBYQA), and multi-start/hybrid pipelines.
* Built-in Gaussian and Laplace negative log-likelihoods plus custom losses.
* Confidence-interval extraction and practical identifiability checks.
* Profile extension beyond the parameter bounds (`extend_profile`) to check whether a parameter becomes identifiable with wider bounds.
* CSV/DataFrame export, Markdown reports, and optional plotting helpers.

## Next steps

* See [Model and profile definitions](profile_definitions.md) for the model class and the definitions of the three profiles.
* See [Profiling options](profiling_options.md) for what each profiling argument does and how it affects the result and the runtime, and for extending profiles beyond the bounds.
* See the [API reference](api.md) for a complete list of types and functions.
* See [Choosing a loss and threshold](loss_and_threshold.md) for which losses get the ``\chi^2`` threshold and how to convert others.
* See [Analytical examples](analytical_examples.md) for two ODE models with exact solutions, derived step by step by hand and compared with the package results.
* See [SIR example](sir_example.md) for a nonlinear epidemic model with noisy data, with and without changepoints.

## License

This package is released under the MIT license.
