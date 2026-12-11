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

The population is split into susceptible (``S``) and infected (``I``)
fractions; recovered individuals are not needed for the observations.

```math
\dot S = -\beta(t)\,S\,I, \qquad \dot I = \beta(t)\,S\,I - \gamma\,I,
\qquad S(0) = 1 - I_0, \quad I(0) = I_0, \qquad t = 0,\dots,100 .
```

* ``\gamma`` is the recovery rate (``1/\gamma`` is the mean infectious period).
* ``I_0`` is the initial infected fraction.
* ``\beta(t)`` is the transmission rate. It changes at the changepoints
  ``\tau_1 = 30`` and ``\tau_2 = 60``, for example after an intervention and
  its relaxation:

```math
\beta(t) = \begin{cases} \beta_1, & t \le \tau_1 \\ \beta_2, & \tau_1 < t \le \tau_2 \\ \beta_3, & t > \tau_2 . \end{cases}
```

The ODE is integrated numerically (`Tsit5`, tolerances ``10^{-10}``/``10^{-8}``)
segment by segment: at each changepoint the integration restarts from the state
``(S, I)`` reached at the end of the previous segment, so the state is
continuous and only the rate changes.

## Observation model and data

Only a fraction of the infected are reported. The observed quantity is the
reported prevalence

```math
y(t) = \rho\,N\,I(t)\;e^{\varepsilon_t}, \qquad \varepsilon_t \sim \mathcal N(0, \sigma^2),
\qquad N = 10^5,\ \sigma = 0.1,
```

where ``\rho \in (0, 1]`` is the **reporting fraction**: the share of infected
individuals that appear in the data (for example because of limited testing).
The noise is multiplicative (log-normal), i.e. Gaussian on the log scale,
``\log y(t) = \log(\rho N I(t)) + \varepsilon_t``, which suits count-like data
whose errors grow with the level. The data are simulated at the true values
below with a fixed random seed; they range from 5 to about 5200 reported cases.

| Parameter | Meaning | Type | True value |
|:--|:--|:--|:--|
| ``\gamma`` | recovery rate | global | 0.1 |
| ``\rho`` | reporting fraction | global | 0.5 |
| ``I_0`` | initial infected fraction | global | ``10^{-4}`` |
| ``\beta_1, \beta_2, \beta_3`` | transmission rate in segments 1–3 | segment-specific | 0.25, 0.07, 0.20 |
| ``\tau_1, \tau_2`` | changepoints | | 30, 60 |

So ``n_\mathrm{g} = 3``, ``n_\mathrm{s} = 1``, ``K = 2`` and ``p = 3 + 3 \cdot 1 = 6``.

## Parameterization

``\gamma``, ``I_0`` and the ``\beta_\ell`` are estimated as ``\log_{10}``
values; ``\rho`` is estimated directly.

* The rates and ``I_0`` must be positive and are uncertain over orders of
  magnitude (``I_0`` between ``10^{-7}`` and ``10^{-2}``). On the log scale
  every value is positive, also when a profile is extended beyond its bounds,
  and a factor of 10 is the same distance everywhere, which makes the profiles
  closer to parabolas and the optimization easier.
* ``\rho`` is a fraction with the physical upper bound 1 and is not uncertain
  over orders of magnitude, so the log scale brings no advantage; it is kept on
  the natural scale and its profile is never extended beyond 1.

Bounds: ``\log_{10}\gamma \in [-2, 0]``, ``\rho \in [0.05, 1]``,
``\log_{10} I_0 \in [-7, -2]``, ``\log_{10}\beta_\ell \in [-6, 0.3]``.

## Loss and threshold

With Gaussian noise on the log scale and known ``\sigma``, the
``-2 \log``-likelihood is, up to a constant,

```math
L(\theta, \tau) = \sum_{t=0}^{100} \frac{\bigl(\log y(t) - \log(\rho N I(t;\theta,\tau))\bigr)^2}{\sigma^2},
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
  (`extend_profile`), except ``\rho``, whose bound 1 is physical.
* Changepoint profiles: window ``w = 10``, minimum segment length 10.
* Joint profiles: window ``w = 3``, step 1, coordinate search
  (`cp_search = :local`).

On 16 threads the analysis took 9 s (reference fit), 27 s (conditional
profiles), 1.5 s (extension), 18 s (changepoint profiles) and 418 s (joint
profiles).

## Results with two changepoints

The reference fit reached a loss of 80.98, and no profile found a lower one.
All 95% intervals contain the true values.

| Parameter (true) | Estimate | Conditional interval | Joint interval |
|:--|:--|:--|:--|
| ``\gamma`` (0.1) | 0.0303 | [0.0277, 0.196] | [0.0257, 0.196] |
| ``\rho`` (0.5) | 0.266 | [0.171, 1] open above | [0.171, 1] open above |
| ``I_0`` (``10^{-4}``) | ``1.92\times10^{-4}`` | ``[4.80, 29.8]\times10^{-5}`` | ``[4.73, 29.8]\times10^{-5}`` |
| ``\beta_1`` (0.25) | 0.180 | [0.174, 0.345] | [0.174, 0.345] |
| ``\beta_2`` (0.07) | ``1.0\times10^{-6}`` | ``(0, 0.168]`` open below | ``(0, 0.168]`` open below |
| ``\beta_3`` (0.20) | 0.124 | [0.117, 0.299] | [0.115, 0.299] |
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

*What the data determine.* The prevalence grows by ``(\beta_\ell S - \gamma)``
per day. Up to the second changepoint few people are infected, ``S`` stays
above 0.98, and only in the last segment does it fall, to 0.76 at ``t = 100``.
The data therefore mainly determine the net growth rate
``\beta_\ell - \gamma`` in each segment and the product ``\rho I_0`` (the
reported prevalence at the start):

| Quantity | True | Estimated |
|:--|:--|:--|
| ``\beta_1 - \gamma`` | 0.150 | 0.149 |
| ``\beta_2 - \gamma`` | −0.030 | −0.030 |
| ``\beta_3 - \gamma`` | 0.100 | 0.094 |
| ``\rho\,I_0`` | ``5.0\times10^{-5}`` | ``5.1\times10^{-5}`` |

The combinations are estimated accurately, but the individual parameters can
trade off against each other. This explains the pattern of the intervals:

* ``\gamma`` and the ``\beta_\ell`` have wide intervals and low point
  estimates: a lower ``\gamma`` with lower ``\beta_\ell`` gives almost the same
  net growth rates. The intervals still contain the true values.
* ``\beta_2`` is not identifiable from below. Between the changepoints the
  prevalence falls at rate ``\gamma - \beta_2``, and any ``\beta_2`` close to
  zero with a matching ``\gamma`` explains this decline. The estimate lies at
  the lower bound ``10^{-6}``, and the profile stays flat when it is extended
  to ``10^{-9.15}`` (purple region), so the open interval reflects the data
  and not a bound that is too tight.
* ``\rho`` is identifiable only from below. A larger reporting fraction is
  compensated by a smaller ``I_0``; values below 0.17 would need an ``I_0``
  outside the plausible range, but every value up to the physical bound 1 fits.

*Changepoints.* Both changepoints are sharply determined: a change in
``\beta`` creates a kink in the log prevalence, and with 101 observations and
``\sigma = 0.1`` moving it by one or two days already worsens the fit beyond
the threshold. ``\mathrm{CS}_1 = \{29, 30\}`` and ``\mathrm{CS}_2 = \{60\}``.

*Joint versus conditional.* Because the changepoints are so precise, letting
them move changes the intervals only slightly (lower ends of ``\gamma``,
``I_0`` and ``\beta_3``).

## Baseline without changepoints

For comparison, the same SIR model, observation model, noise, bounds and
settings are used with one constant transmission rate ``\beta = 0.25`` and new
data (`BaselinePLEProblem`, ``p = 4``). The reference fit reached a loss of
83.00 (2 s), and the profiles took 3 s.

| Parameter (true) | Estimate | 95% interval |
|:--|:--|:--|
| ``\gamma`` (0.1) | 0.101 | [0.0910, 0.112] |
| ``\rho`` (0.5) | 0.508 | [0.446, 0.585] |
| ``I_0`` (``10^{-4}``) | ``9.92\times10^{-5}`` | ``[8.71, 11.2]\times10^{-5}`` |
| ``\beta`` (0.25) | 0.251 | [0.242, 0.261] |

![Baseline profiles of the SIR model without changepoints](assets/sir/sir_baseline_profiles.png)

All four parameters are identifiable with narrow intervals, and no profile is
open. Without an intervention the epidemic keeps growing until the depletion of
susceptibles slows it down (``S`` falls to 0.12). This curvature separates
``\beta`` from ``\gamma`` and ``\rho`` from ``I_0``; with the changepoints,
the epidemic is held back in the second segment and ``S`` falls much less.
The two data sets differ in their trajectories, not only in the changepoints,
so the comparison shows how much less information a trajectory that never
depletes the susceptibles carries, not an effect of the changepoints alone.
