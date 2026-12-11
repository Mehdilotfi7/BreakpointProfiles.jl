# Analytical examples

This page works through two small ODE models by hand: one without and one with
a changepoint. Their profiles and confidence intervals have closed forms, so
the exact answers are known in advance. The test file
`test/test_analytical.jl` checks that the package reproduces every value on
this page, and `examples/baseline_and_changepoint.jl` runs the same models.

Both models are ODEs. They are evaluated with the exact solution of the ODE,
derived below, not with a numerical solver, so that the reference values
contain no integration error.

**Why noise-free data and ``\sigma = 1``.** The data in both examples are
noise-free: they equal the expected values of the model (an "Asimov" data set),
so the best fit is exact and every value can be derived by hand. A confidence
interval still needs a noise level, because it measures how far a parameter can
move before the fit becomes implausible given the measurement noise. With
noise-free data the noise level cannot be estimated, so it is assumed:
``\sigma = 1``, which makes the loss the plain sum of squares. The intervals are
therefore those the package should compute for measurements with noise
``\sigma = 1``. For a fixed changepoint the models are linear in their
parameters, so noisy data with ``\sigma = 1`` give intervals of exactly the same
width, centered at the noisy estimate instead of the true value. Other noise
levels scale all intervals: ``\sigma = 2`` doubles every width. With real noise,
the changepoint profile can also change shape and the best changepoint time can
move; `examples/sir_changepoints.jl` shows profiles of a model with noisy data.

## Example 1: no changepoint

### Model

```math
\dot u(t) = a, \qquad u(0) = u_0, \qquad t = 0, \dots, 50 .
```

Two parameters, both global: the initial value ``u_0`` and the rate ``a``.

### Solution

Integrating from ``0`` to ``t``,

```math
u(t) = u(0) + \int_0^t a \, ds = u_0 + a\,t .
```

### Data and loss

The data are the solution at the true values ``u_0 = 5``, ``a = 0.2``, without
noise: ``y_t = 5 + 0.2\,t``. The loss is the sum of squares,

```math
L(u_0, a) = \sum_{t=0}^{50} \bigl(y_t - u_0 - a\,t\bigr)^2 ,
```

which is the ``-2 \log``-likelihood for Gaussian errors with ``\sigma = 1``
(up to a constant), so the ``\chi^2`` threshold applies.

### Best fit and reference loss

The data lie exactly on the model, so ``\hat u_0 = 5``, ``\hat a = 0.2`` and the
reference loss is ``\hat L = 0``. The threshold is
``\hat L + \chi^2_{1,0.95} = 0 + 3.8415 = 3.8415``.

### Profiles

Write ``d_0 = u_0 - 5`` and ``d_1 = a - 0.2``. Since ``y_t = 5 + 0.2\,t``, each
residual is ``-(d_0 + d_1 t)``, and with ``\sum_t 1 = 51``,
``\sum_t t = 1275`` and ``\sum_t t^2 = 42925``,

```math
L = \sum_t (d_0 + d_1 t)^2 = 51\,d_0^2 + 2\cdot1275\,d_0 d_1 + 42925\,d_1^2 .
```

*Profile of ``u_0``.* Fix ``d_0`` and minimize over ``d_1``:
``\partial L/\partial d_1 = 2550\,d_0 + 85850\,d_1 = 0`` gives
``d_1 = -1275\,d_0/42925``, and substituting back,

```math
PL(u_0) = \Bigl(51 - \frac{1275^2}{42925}\Bigr) d_0^2
        = \frac{563550}{42925}\,(u_0 - 5)^2 = 13.1287\,(u_0 - 5)^2 .
```

*Profile of ``a``.* Fix ``d_1`` and minimize over ``d_0``:
``d_0 = -1275\,d_1/51 = -25\,d_1``, so

```math
PL(a) = \Bigl(42925 - \frac{1275^2}{51}\Bigr) d_1^2 = 11050\,(a - 0.2)^2 .
```

### Confidence intervals

Setting each profile ``\le 3.8415``:

| Parameter | Profile | Half-width | 95% CI |
|:--|:--|:--|:--|
| ``u_0`` | ``13.1287\,(u_0-5)^2`` | ``\sqrt{3.8415/13.1287} = 0.54092`` | ``[4.45908,\ 5.54092]`` |
| ``a`` | ``11050\,(a-0.2)^2`` | ``\sqrt{3.8415/11050} = 0.018645`` | ``[0.181355,\ 0.218645]`` |

The re-fit of the other parameter matters: with ``a`` held at ``0.2`` instead
of re-fitted, the curve for ``u_0`` would be ``51\,(u_0-5)^2`` and the interval
half as wide.

## Example 2: one changepoint

### Model

The rate now changes value at the changepoint ``\tau``:

```math
\dot u(t) = a(t), \qquad u(0) = u_0, \qquad
a(t) = \begin{cases} a^{(1)}, & t \le \tau \quad (\text{segment } 1)\\
                     a^{(2)}, & t > \tau \quad (\text{segment } 2) \end{cases}
```

* ``u_0`` is a **global** parameter (one value for the whole series).
* ``a`` is a **segment-specific** parameter: one parameter with the value
  ``a^{(1)}`` in segment 1 and ``a^{(2)}`` in segment 2.

So ``n_\mathrm{g} = 1``, ``n_\mathrm{s} = 1``, ``K = 1`` and the parameter
vector is ``\theta = (u_0, a^{(1)}, a^{(2)})`` with ``p = 1 + 2 \cdot 1 = 3``. In
the code these are `u0`, `a1`, `a2` (`n_global = 1`, `n_segment_specific = 1`).

### Solution: restart at the changepoint

The ODE is integrated segment by segment, and the state at the end of one
segment is the initial state of the next. This is also what the package's ODE
solver does at each changepoint.

*Segment 1* (``0 \le t \le \tau``): ``\dot u = a^{(1)}``, ``u(0) = u_0``, so

```math
u(t) = u_0 + a^{(1)} t, \qquad u(\tau) = u_0 + a^{(1)}\tau .
```

*Segment 2* (``t > \tau``): ``\dot u = a^{(2)}``, starting from ``u(\tau)``:

```math
u(t) = u(\tau) + \int_\tau^t a^{(2)}\,ds = u_0 + a^{(1)}\tau + a^{(2)}(t - \tau).
```

Both pieces give ``u_0 + a^{(1)}\tau`` at ``t = \tau``, so the state is
continuous and only its slope changes. In one line,
``u(t) = u_0 + a^{(1)}\min(t,\tau) + a^{(2)}\max(t-\tau,0)``, which is linear
in ``\theta`` for fixed ``\tau``: ``u = X(\tau)\,\theta`` with columns
``1``, ``\min(t,\tau)`` and ``\max(t-\tau,0)``.

### Data and loss

True values ``u_0 = 5``, ``a^{(1)} = 0.2``, ``a^{(2)} = 0.5``, ``\tau = 20``, no
noise: ``y_t = 5 + 0.2\,t`` for ``t \le 20`` and ``y_t = 9 + 0.5\,(t-20)`` after
(``y_0 = 5``, ``y_{20} = 9``, ``y_{50} = 24``). The loss is again the sum of
squares (``\sigma = 1``),

```math
L(\theta, \tau) = \sum_{t=0}^{50} \bigl(y_t - u(t;\theta,\tau)\bigr)^2 .
```

### Best fit and reference loss

The fit is exact: ``\hat\theta = (5, 0.2, 0.5)``, ``\hat\tau = 20``,
``\hat L = 0``. Threshold: ``0 + 3.8415 = 3.8415``.

### Conditional profiles (``\tau`` fixed at 20)

With ``y = X\hat\theta``, the loss is the quadratic form
``L(\theta) = (\theta - \hat\theta)^\top X^\top X (\theta - \hat\theta)``.
Minimizing it over all parameters except ``\theta_i`` (as in Example 1, now
with three parameters) gives

```math
PL_i(\theta_i) = \frac{(\theta_i - \hat\theta_i)^2}{[(X^\top X)^{-1}]_{ii}} .
```

For ``\tau = 20``, with ``\sum_t \min(t,20) = 810``,
``\sum_t \max(t-20,0) = 465``, ``\sum_t \min(t,20)^2 = 14870``,
``\sum_t \max(t-20,0)^2 = 9455`` and
``\sum_t \min(t,20)\max(t-20,0) = 9300``:

```math
X^\top X = \begin{pmatrix} 51 & 810 & 465 \\ 810 & 14870 & 9300 \\ 465 & 9300 & 9455 \end{pmatrix},
\qquad
\operatorname{diag}\,(X^\top X)^{-1} = \Bigl(\tfrac{34907}{223482},\ \tfrac{143}{186235},\ \tfrac{487}{1649510}\Bigr).
```

| Parameter | Profile | 95% CI |
|:--|:--|:--|
| ``u_0`` | ``6.40221\,(u_0-5)^2`` | ``[4.22539,\ 5.77461]`` |
| ``a^{(1)}`` | ``1302.343\,(a^{(1)}-0.2)^2`` | ``[0.14569,\ 0.25431]`` |
| ``a^{(2)}`` | ``3387.084\,(a^{(2)}-0.5)^2`` | ``[0.46632,\ 0.53368]`` |

The interval for ``u_0`` is wider than in Example 1 (``[4.459, 5.541]``),
because ``u_0`` is now informed mainly by the 21 observations of segment 1.

### Changepoint profile (window ``w = 7``)

At each candidate ``\tau`` the best fit is ordinary least squares, so the
profile is the residual sum of squares of the fit with that ``\tau``:

```math
PL^{\mathrm{CP}}(\tau) = \min_\theta L(\theta,\tau)
 = y^\top \bigl(I - X(\tau)\,(X(\tau)^\top X(\tau))^{-1} X(\tau)^\top\bigr)\,y .
```

The reference is ``\min\{\hat L, \min_\tau PL^{\mathrm{CP}}(\tau)\} = 0``, so
the threshold is again ``3.8415``.

| ``\tau`` | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 | 26 | 27 |
|:--|--|--|--|--|--|--|--|--|--|--|--|--|--|--|--|
| ``PL^{\mathrm{CP}}`` | 10.421 | 7.962 | 5.755 | 3.838 | 2.254 | 1.050 | 0.280 | 0 | 0.271 | 0.988 | 2.061 | 3.418 | 4.999 | 6.755 | 8.645 |

The values are exact fractions, e.g. ``PL^{\mathrm{CP}}(16) = 86769/22610 = 3.83764``
and ``PL^{\mathrm{CP}}(25) = 1712403/342550 = 4.99899``. The 95% confidence set
is ``\mathrm{CS} = \{16, \dots, 24\}``: one group of times, inside the window
on both sides. ``\tau = 16`` is included by a small margin
(``3.83764 < 3.84146``).

### Joint profiles (``\tau`` re-fitted, window ``w = 4``)

For each ``\tau`` in ``\{16, \dots, 24\}`` the conditional profile is again a
parabola, centered at that ``\tau``'s own best fit:

```math
PL_\tau(\theta_i) = \mathrm{RSS}_\tau + \frac{(\theta_i - \hat\theta_{i,\tau})^2}{c_{i,\tau}},
\qquad c_{i,\tau} = [(X(\tau)^\top X(\tau))^{-1}]_{ii},
```

and the joint profile is their lower envelope,
``PL^{\mathrm{joint}}(\theta_i) = \min_\tau PL_\tau(\theta_i)``. Its reference
is ``\min_\tau \mathrm{RSS}_\tau = 0`` (at ``\tau = 20``). The values of
``\theta_i`` below the threshold at a given ``\tau`` are
``\hat\theta_{i,\tau} \pm \sqrt{(3.8415 - \mathrm{RSS}_\tau)\,c_{i,\tau}}``, and
the joint interval is the union over ``\tau``. For ``u_0``:

| ``\tau`` | ``\mathrm{RSS}_\tau`` | ``\hat u_{0,\tau}`` | ``c_{1,\tau}`` | ``u_0`` below the threshold |
|:--|:--|:--|:--|:--|
| 16 | 3.8376 | 5.2879 | 0.18731 | ``[5.2612,\ 5.3147]`` |
| 17 | 2.2537 | 5.2237 | 0.17827 | ``[4.6916,\ 5.7557]`` |
| 18 | 1.0505 | 5.1545 | 0.17016 | ``[4.4653,\ 5.8436]`` |
| 19 | 0.2802 | 5.0801 | 0.16284 | ``[4.3185,\ 5.8416]`` |
| 20 | 0 | 5.0000 | 0.15620 | ``[4.2254,\ 5.7746]`` |
| 21 | 0.2714 | 4.9139 | 0.15014 | ``[4.1817,\ 5.6460]`` |
| 22 | 0.9878 | 4.8241 | 0.14460 | ``[4.1817,\ 5.4665]`` |
| 23 | 2.0609 | 4.7326 | 0.13951 | ``[4.2342,\ 5.2310]`` |
| 24 | 3.4180 | 4.6405 | 0.13481 | ``[4.4016,\ 4.8795]`` |

The intervals overlap, so the union is one interval:

| Parameter | Joint 95% CI | Conditional 95% CI |
|:--|:--|:--|
| ``u_0`` | ``[4.18172,\ 5.84363]`` | ``[4.22539,\ 5.77461]`` |
| ``a^{(1)}`` | ``[0.11560,\ 0.26837]`` | ``[0.14569,\ 0.25431]`` |
| ``a^{(2)}`` | ``[0.46121,\ 0.54311]`` | ``[0.46632,\ 0.53368]`` |

Each joint interval contains the conditional one; the extra width is the
contribution of the uncertainty in the changepoint time. The upper end for
``u_0`` comes from ``\tau = 18`` and the lower end from ``\tau = 21``–``22``:
an earlier change can be offset by a larger initial value, a later change by a
smaller one.

## Package results

The script `examples/baseline_and_changepoint.jl` profiles both models with
the package (local BOBYQA, numerical profiling; the models are evaluated with
their exact solutions). It reproduces every exact value above:

| Mode | Quantity | Exact 95% CI | Package 95% CI |
|:--|:--|:--|:--|
| Baseline | ``u_0`` | ``[4.45908,\ 5.54092]`` | ``[4.45908,\ 5.54092]`` |
| Baseline | ``a`` | ``[0.181355,\ 0.218645]`` | ``[0.181355,\ 0.218645]`` |
| Conditional | ``u_0`` | ``[4.22539,\ 5.77461]`` | ``[4.22539,\ 5.77461]`` |
| Conditional | ``a^{(1)}`` | ``[0.14569,\ 0.25431]`` | ``[0.14569,\ 0.25431]`` |
| Conditional | ``a^{(2)}`` | ``[0.46632,\ 0.53368]`` | ``[0.46632,\ 0.53368]`` |
| Changepoint | ``\tau`` | ``\{16, \dots, 24\}`` | ``\{16, \dots, 24\}`` |
| Joint | ``u_0`` | ``[4.18172,\ 5.84363]`` | ``[4.18172,\ 5.84363]`` |
| Joint | ``a^{(1)}`` | ``[0.11560,\ 0.26837]`` | ``[0.11560,\ 0.26837]`` |
| Joint | ``a^{(2)}`` | ``[0.46121,\ 0.54311]`` | ``[0.46121,\ 0.54311]`` |

The test file `test/test_analytical.jl` repeats this comparison on every test
run, with relative tolerances of ``10^{-5}`` (baseline and conditional),
``10^{-6}`` (changepoint profile values) and ``10^{-4}`` (joint).

Each figure shows the profile (blue), the threshold ``\hat L + 3.84`` (red),
the estimate (green) and the 95% interval (gold). The baseline and conditional
profiles are exact parabolas; the joint profiles are lower envelopes of
parabolas.

**Example 1, without changepoint:**

![Baseline profiles of Example 1](assets/examples/baseline_profiles.png)

**Example 2, conditional profiles** (``\tau = 20`` fixed):

![Conditional profiles of Example 2](assets/examples/conditional_profiles.png)

**Example 2, changepoint profile** (gold: members of the confidence set):

![Changepoint profile of Example 2](assets/examples/changepoint_profile.png)

**Example 2, joint profiles** (``\tau`` re-fitted within ``\pm 4``):

![Joint profiles of Example 2](assets/examples/joint_profile.png)
