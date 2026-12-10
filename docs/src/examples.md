# Examples

## Baseline and changepoint-aware profiling

The runnable example `examples/baseline_and_changepoint.jl` compares an ODE
model without changepoints with one that has a single changepoint:

* without changepoint: ``\dot u = a``, ``u(0) = u_0``, with solution
  ``u(t) = u_0 + a\,t``;
* with changepoint: ``\dot u = a(t)``, ``u(0) = u_0``, where the rate is
  segment-specific, ``a(t) = a^{(1)}`` before and ``a^{(2)}`` after the
  changepoint, and ``u_0`` is global. Integrating segment by segment and
  restarting at the changepoint from the state reached there gives a
  continuous, piecewise-linear solution.

The script evaluates both models with these exact solutions instead of a
numerical solver, so the results can be checked against closed-form answers.
The page [Analytical examples](analytical_examples.md) derives every step by
hand: model, solution, loss, best fit, profiles, threshold and intervals. The
example demonstrates the complete workflow using a local BOBYQA optimizer:

1. Baseline parameter profiles with `BaselinePLEProblem` and
   `profile_all_parameters`.
2. Conditional parameter profiles with changepoints fixed.
3. A changepoint-location profile with all parameters re-optimized.
4. A joint parameter profile with the changepoint treated as a nuisance
   variable.

Run it from the package root:

```bash
julia --project=. examples/baseline_and_changepoint.jl
```

The true parameters are `u0 = 5`, `a = 0.2` without changepoint, and
`u0 = 5`, `a1 = 0.2` and `a2 = 0.5` with the changepoint at
day 20. Both use residual-sum-of-squares objectives and the
95% Wilks threshold `χ²(1, 0.95) = 3.8415`.

| Analysis | Quantity | Estimate | Approximate 95% interval |
|---|---|---:|---:|
| Baseline | `u0` | 5.0 | [4.459, 5.541] |
| Baseline | `a` | 0.2 | [0.181, 0.219] |
| Conditional | `u0` | 5.0 | [4.225, 5.775] |
| Conditional | `a1` | 0.2 | [0.146, 0.254] |
| Conditional | `a2` | 0.5 | [0.466, 0.534] |
| Joint | `u0` | 5.0 | [4.182, 5.844] |
| Changepoint location | day | 20 | [16, 24] |

The joint interval for `u0` is wider than the conditional interval because the
changepoint location is estimated rather than held fixed. The changepoint
profile reaches its minimum at day 20, and its sub-threshold region contains
the true transition. These are validation examples with known answers, not
estimates of runtime or performance on large models.

### Baseline profiles

![Baseline parameter profile-likelihood curves](assets/examples/baseline_profiles.png)

### Conditional profiles

![Conditional parameter profile-likelihood curves with the changepoint fixed](assets/examples/conditional_profiles.png)

### Changepoint-location profile

![Profile likelihood for the changepoint location](assets/examples/changepoint_profile.png)

### Joint profile

![Joint profile likelihood with the changepoint re-optimized](assets/examples/joint_profile.png)

## Analytical test models

The two models of the example above, their exact solutions and the exact
profiles and intervals of all four modes are derived step by step on the page
[Analytical examples](analytical_examples.md). The test file
`test/test_analytical.jl` checks the package against these values.

## Plotting

Loading `Plots.jl` enables the plotting extension, including `plot_profiles`:

```julia
using BreakpointProfiles, Plots

# Conditional parameter profiles (changepoints fixed)
profiles = [profile_parameter(prob, i) for i in 1:length(prob)]
plot_profiles(profiles; filename="profiles.png")

# Joint parameter profiles (changepoints re-optimized)
joint_profiles = [profile_parameter_joint(prob, i) for i in 1:length(prob)]
plot_profiles(joint_profiles; filename="joint_profiles.png",
              title="Joint profiles")

# Changepoint profiles: each panel uses its own minimum + 3.84 as threshold
cp_profiles = profile_all_changepoints(prob; window=7)
plot_cp_profiles(cp_profiles; filename="cp_profiles.png")
```

Plotting is optional; `Plots.jl` is a weak dependency and is not installed as a
required package dependency.
