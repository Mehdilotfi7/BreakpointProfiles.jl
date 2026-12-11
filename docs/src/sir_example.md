# SIR example

This page applies all profile types to a nonlinear ODE model with noisy data:
an SIR epidemic model whose transmission rate changes at two changepoints, and
the same model without changepoints. It is the nonlinear example of the
application note. The scripts `examples/sir_changepoints.jl` and
`examples/sir_baseline.jl` reproduce every number and figure on this page
(results and PDFs in `examples/sir_output/`):

```bash
julia --project=. -t 16 examples/sir_changepoints.jl
julia --project=. -t 16 examples/sir_baseline.jl
```

Unlike the [Analytical examples](analytical_examples.md), the SIR model has no
closed-form solution, so it is solved numerically and the true profiles are not
known; the analytical examples show that the profiling itself is exact.

## Model

A population of ``N = 100\,000`` people is split into susceptible (``S``) and
infected (``I``) people, counted as numbers of people; recovered people are
not needed for the observations.

```math
\dot S = -\beta(t)\,\frac{S\,I}{N}, \qquad
\dot I = \beta(t)\,\frac{S\,I}{N} - \gamma\,I,
\qquad S(0) = N - I_0, \quad I(0) = I_0, \qquad t = 0,\dots,100 .
```

* ``\beta(t)`` is the transmission rate. ``S/N`` is the share of susceptibles,
  so ``\beta\,S/N`` is the number of new infections caused by one infected
  person per day.
* ``\gamma`` is the recovery rate (``1/\gamma`` is the mean infectious period
  in days).
* ``I_0`` is the number of infected people at ``t = 0``.

The transmission rate changes at the changepoints ``\tau_1 = 30`` and
``\tau_2 = 60``, for example after an intervention and its relaxation:

```math
\beta(t) = \begin{cases} \beta_1, & t \le \tau_1 \\ \beta_2, & \tau_1 < t \le \tau_2 \\ \beta_3, & t > \tau_2 . \end{cases}
```

The ODE is integrated numerically (`Tsit5`, relative tolerance ``10^{-10}``,
absolute tolerance ``10^{-6}`` people) segment by segment: at each changepoint
the integration restarts from the state ``(S, I)`` reached at the end of the
previous segment, so the state is continuous and only the rate changes.

## Observation model and data

The number of infected people is observed every day with multiplicative
measurement noise:

```math
y(t) = I(t)\;e^{\varepsilon_t}, \qquad \varepsilon_t \sim \mathcal N(0, \sigma^2), \qquad \sigma = 0.1 .
```

Equivalently, ``\log y(t) = \log I(t) + \varepsilon_t``: the noise is Gaussian
on the log scale, so the error is about ``\pm 10\%`` of the current level,
which suits count-like data. The data are simulated at the true values below
with a fixed random seed; they range from 10 to about 10 400 people (the true
peak is 9290 infected at ``t = 100``).

| Parameter | Meaning | Type | True value |
|:--|:--|:--|:--|
| ``\gamma`` | recovery rate | global | 0.1 per day |
| ``I_0`` | infected people at ``t = 0`` | global | 10 |
| ``\beta_1, \beta_2, \beta_3`` | transmission rate in segments 1–3 | segment-specific | 0.25, 0.07, 0.20 per day |
| ``\tau_1, \tau_2`` | changepoints | | 30, 60 |

So ``n_\mathrm{g} = 2``, ``n_\mathrm{s} = 1``, ``K = 2`` and ``p = 2 + 3 \cdot 1 = 5``.

## Parameterization

All parameters are estimated as ``\log_{10}`` values. They must be positive and
are uncertain over orders of magnitude (``I_0`` between 0.01 and 1000 people,
the rates between ``10^{-6}`` and 2 per day). On the log scale every value is
positive, also when a profile is extended beyond its bounds, and a factor of 10
is the same distance everywhere, which makes the profiles closer to parabolas
and the optimization easier.

Bounds: ``\log_{10}\gamma \in [-2, 0]``, ``\log_{10} I_0 \in [-2, 3]``,
``\log_{10}\beta_\ell \in [-6, 0.3]``.

## Loss and threshold

With Gaussian noise on the log scale and known ``\sigma``, the
``-2 \log``-likelihood is, up to a constant,

```math
L(\theta, \tau) = \sum_{t=0}^{100} \frac{\bigl(\log y(t) - \log I(t;\theta,\tau)\bigr)^2}{\sigma^2},
```

which is the built-in loss [`GaussianLogNLL(0.1)`](@ref GaussianLogNLL). (It
clamps values below 1 before taking logs; all data and simulations here are
above 1.) Because this is the correct ``-2 \log``-likelihood of the
observation model, the ``\chi^2_1`` threshold applies: values are inside the
95% interval if their profile is at most ``\chi^2_{1,0.95} = 3.84`` above the
reference loss.

## Fitting and profiling settings

* Reference fit: multi-start BOBYQA with 50 starts (perturbation 50% of the
  bound range, 4000 evaluations, seed 1) from the true values, with the
  changepoints at 30 and 60.
* Profiles: 5-start BOBYQA at each point, 60 points per direction at most,
  no L-BFGS polish.
* Profiles that end open at a bound are extended by 50% of their range
  (`extend_profile`).
* Changepoint profiles: window ``w = 10``, minimum segment length 10.
* Joint profiles: window ``w = 3``, step 1, coordinate search
  (`cp_search = :local`).

On 16 threads the analysis took 6 s (reference fit), 9 s (conditional
profiles), 1 s (extension), 15 s (changepoint profiles) and 140 s (joint
profiles).

## Results with two changepoints

The reference fit reached a loss of 81.09, and no profile found a lower one.
All 95% intervals contain the true values.

| Parameter (true) | Estimate | Conditional interval | Joint interval |
|:--|:--|:--|:--|
| ``\gamma`` (0.1) | 0.073 | [0.028, 0.114] | [0.028, 0.114] |
| ``I_0`` (10) | 10.2 | [9.57, 10.9] | [9.47, 10.9] |
| ``\beta_1`` (0.25) | 0.222 | [0.175, 0.264] | [0.175, 0.264] |
| ``\beta_2`` (0.07) | 0.043 | ``(0, 0.085]`` open below | ``(0, 0.085]`` open below |
| ``\beta_3`` (0.20) | 0.167 | [0.117, 0.216] | [0.117, 0.216] |
| ``\tau_1`` (30) | 30 | ``\mathrm{CS}_1 = \{29, 30\}`` | |
| ``\tau_2`` (60) | 60 | ``\mathrm{CS}_2 = \{60\}`` | |

**Conditional profiles** (changepoints fixed; the purple region is the part of
the ``\beta_2`` profile computed beyond its original lower bound):

![Conditional profiles of the SIR model](assets/sir/sir_conditional_profiles.png)

**Changepoint profiles:**

![Changepoint profiles of the SIR model](assets/sir/sir_changepoint_profiles.png)

**Joint profiles** (changepoints re-fitted within ``\pm 3`` days):

![Joint profiles of the SIR model](assets/sir/sir_joint_profiles.png)

### Interpretation

*What the data determine.* The number of infected people grows by
``(\beta_\ell S/N - \gamma)`` per person and day. Up to the second changepoint
few people are infected (``S/N`` stays above 0.97), and only in the last
segment does it fall, to 0.76 at ``t = 100``. The data therefore mainly
determine the starting level ``I_0`` and the net growth rate
``\beta_\ell - \gamma`` in each segment:

| Quantity | True | Estimated |
|:--|:--|:--|
| ``I_0`` | 10 | 10.2 |
| ``\beta_1 - \gamma`` | 0.150 | 0.149 |
| ``\beta_2 - \gamma`` | −0.030 | −0.030 |
| ``\beta_3 - \gamma`` | 0.100 | 0.095 |

``I_0`` is observed directly at the start of the series and has a narrow
interval. The net growth rates are estimated accurately, but ``\gamma`` and the
``\beta_\ell`` can trade off against each other: a lower ``\gamma`` with lower
``\beta_\ell`` gives almost the same growth rates. This explains the pattern of
the intervals:

* ``\gamma`` and the ``\beta_\ell`` have wide intervals, and their estimates
  are somewhat low; the intervals still contain the true values.
* ``\beta_2`` is not identifiable from below. Between the changepoints the
  number of infected falls at the rate ``\gamma - \beta_2 S/N \approx 0.03``,
  and ``\beta_2`` close to zero with ``\gamma \approx 0.03`` also explains this
  decline, at a loss only 2.2 above the reference. The profile stays at this
  level when it is extended to ``10^{-9.15}`` (purple region), so the open
  interval reflects the data and not a bound that is too tight.
* The kinks at ``\Delta``loss ``\approx 2.2`` in the profiles of ``\gamma``,
  ``\beta_1`` and ``\beta_3`` mark the point where ``\beta_2`` reaches zero:
  ``\gamma`` cannot fall below the decline rate of about 0.03, so the
  profiles rise more steeply beyond it.

*Changepoints.* Both changepoints are sharply determined: a change in
``\beta`` creates a kink in ``\log I(t)``, and with 101 observations and
``\sigma = 0.1``, moving it by one or two days already worsens the fit beyond
the threshold. ``\mathrm{CS}_1 = \{29, 30\}`` and ``\mathrm{CS}_2 = \{60\}``.

*Joint versus conditional.* Because the changepoints are so precise, letting
them move changes the intervals only slightly: only the lower end of ``I_0``
moves, from 9.57 to 9.47.

## Baseline without changepoints

For comparison, the same SIR model, observation model, noise, bounds and
settings are used with one constant transmission rate ``\beta = 0.25`` and new
data (`BaselinePLEProblem`, ``p = 3``). The reference fit reached a loss of
83.05 (1 s), and the profiles took 2 s.

| Parameter (true) | Estimate | 95% interval |
|:--|:--|:--|
| ``\gamma`` (0.1) | 0.0998 | [0.0979, 0.1017] |
| ``I_0`` (10) | 10.1 | [9.56, 10.6] |
| ``\beta`` (0.25) | 0.2498 | [0.2478, 0.2518] |

![Baseline profiles of the SIR model without changepoints](assets/sir/sir_baseline_profiles.png)

All three parameters are identifiable with narrow intervals, and no profile is
open. Without an intervention the epidemic keeps growing until the depletion of
susceptibles slows it down (``S/N`` falls to 0.12, with a peak of about 23 000
infected). This curvature separates ``\beta`` from ``\gamma``; with the
changepoints, the epidemic is held back in the second segment and ``S/N``
falls much less. The two data sets differ in their trajectories, not only in
the changepoints, so the comparison shows how much less information a
trajectory that hardly depletes the susceptibles carries, not an effect of the
changepoints alone.
