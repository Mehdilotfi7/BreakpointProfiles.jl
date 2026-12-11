# Examples

The repository contains two worked examples. Both are run from the package
root and write their figures with the Plots.jl extension.

## Analytical examples

`examples/baseline_and_changepoint.jl` profiles two ODE models with exact
solutions: ``\dot u = a`` without a changepoint, and ``\dot u = a(t)`` with a
segment-specific rate that changes from ``a^{(1)}`` to ``a^{(2)}`` at one
changepoint. Because their profiles have closed forms, the package results can
be compared with exact values. The page
[Analytical examples](analytical_examples.md) derives every step by hand
(model, solution, loss, best fit, profiles, threshold and intervals) and shows
that the package reproduces all of them, with figures of all four profile
types.

```bash
julia --project=. examples/baseline_and_changepoint.jl
```

## SIR example

`examples/sir_changepoints.jl` and `examples/sir_baseline.jl` profile a
nonlinear SIR model with noisy data, with two changepoints in the transmission
rate and without changepoints. They include a reference fit, conditional
profiles with an extension beyond the bounds, changepoint profiles and joint
profiles. The page [SIR example](sir_example.md) describes the model, the
observation model, the loss and threshold, the settings, the results and the
figures.

```bash
julia --project=. -t 16 examples/sir_changepoints.jl
julia --project=. -t 16 examples/sir_baseline.jl
```

## Typical workflow and plotting

Loading Plots.jl enables `plot_profiles` and `plot_cp_profiles`. For a problem
`prob` with detected changepoints:

```julia
using BreakpointProfiles, Plots

# conditional profiles of all parameters (changepoints fixed)
cond = profile_all_parameters(prob)
print_summary_table(ple_summary(cond))

# continue profiles that end open at a bound beyond it
cond_ext = extend_profiles(prob, cond)

# the part beyond the original bounds is shaded in its own color
plot_profiles(cond_ext; reference_bounds=(prob.lb, prob.ub),
              filename="conditional.png")

# changepoint profiles and confidence sets
cps = profile_all_changepoints(prob; window=7)
cp_summary(cps)
plot_cp_profiles(cps; labels=["τ₁", "τ₂"], filename="changepoints.png")

# joint profiles (changepoints re-fitted within ±window)
joint = profile_all_parameters_joint(prob; window=3)
plot_profiles(joint; filename="joint.png")
```

`plot_profiles` takes `labels` (axis labels), `relative` (loss relative to the
reference, default), `legend` (position, or `false`) and `title`.
`plot_cp_profiles` uses each profile's own minimum plus `delta` (default 3.84)
as threshold, marks the members of the confidence set and zooms in on the
region near the threshold (`zoom = true`). Plots.jl is a weak dependency and is
not installed with the package.
