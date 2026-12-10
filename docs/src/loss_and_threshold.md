# Choosing a loss and threshold

Profile-likelihood intervals compare each profile with the reference loss
``\hat L`` and accept all values below ``\hat L + \Delta_\alpha``. The default
margin ``\Delta_{0.95} = \chi^2_{1,0.95} = 3.8415`` is valid only if the loss is
``-2 \log L`` of a correctly specified observation model (Wilks' theorem). This
page explains which losses meet this condition and how to convert the others.

## Gaussian ``-2 \log L``

With independent Gaussian noise ``y_{k,t} \sim \mathcal N(\hat y_{k,t}(\theta), \sigma_k^2)``
on channel ``k`` and ``\mathrm{SSE}_k(\theta) = \sum_t (y_{k,t} - \hat y_{k,t}(\theta))^2``,

```math
-2 \log L(\theta) = \sum_k \left[ n_k \log(2\pi) + n_k \log \sigma_k^2 + \frac{\mathrm{SSE}_k(\theta)}{\sigma_k^2} \right].
```

Terms that do not depend on ``\theta`` cancel in every profile difference and
are omitted by the package.

* **Known ``\sigma_k``**: [`GaussianNLL(σ)`](@ref GaussianNLL) returns
  ``\sum_k \mathrm{SSE}_k / \sigma_k^2``. A raw SSE equals this only when
  ``\sigma = 1``. With ``\sigma = 2``, for example, the raw SSE is four times
  too large and the 3.84 threshold gives intervals that are half as wide as they
  should be (about 67% coverage instead of 95% in a simulation).
* **Unknown ``\sigma_k``, profiled out**: setting the derivative with respect to
  ``\sigma_k^2`` to zero gives ``\hat\sigma_k^2(\theta) = \mathrm{SSE}_k(\theta)/n_k``,
  and substituting it back gives, up to a constant,
  ```math
  -2 \log L(\theta) = \sum_k n_k \log\frac{\mathrm{SSE}_k(\theta)}{n_k}.
  ```
  This is [`ProfiledGaussianNLL(per_channel=true)`](@ref ProfiledGaussianNLL).
  `ProfiledGaussianNLL()` uses one ``\sigma`` shared by all channels,
  ``N \log(\mathrm{SSE}/N)``. Profile differences of this loss are the
  likelihood-ratio statistic with ``\sigma_k`` as nuisance parameters, so the
  ``\chi^2_1`` threshold applies. In a simulation with one unknown ``\sigma``,
  95% intervals covered the true value in 90.8% of the replicates at ``n = 10``,
  94.4% at ``n = 30``, 94.7% at ``n = 100`` and 95.1% at ``n = 1000``.

Use `per_channel=true` when channels have different units or noise levels.
Each channel then gets its own ``\hat\sigma_k``, and rescaling a channel (for
example from cases to cases per 100,000) leaves every interval unchanged. Do not
add manual weights on top: weights other than ``1/\sigma_k^2`` turn the
objective into a heuristic loss.

## Laplace (absolute-error) ``-2 \log L``

An absolute-error (L1) loss is the likelihood of Laplace noise with density
``\exp(-|r|/b)/(2b)``:

```math
-2 \log L(\theta) = \sum_k \left[ 2 n_k \log(2 b_k) + \frac{2\,\mathrm{SAE}_k(\theta)}{b_k} \right],
\qquad \mathrm{SAE}_k = \sum_t |y_{k,t} - \hat y_{k,t}(\theta)|.
```

* **Known ``b_k``**: [`LaplaceNLL(b)`](@ref LaplaceNLL) returns
  ``\sum_k 2\,\mathrm{SAE}_k / b_k``.
* **Unknown ``b_k``, profiled out**: ``\hat b_k = \mathrm{SAE}_k / n_k`` gives
  ``\sum_k 2 n_k \log(\mathrm{SAE}_k / n_k)``, which is
  [`ProfiledLaplaceNLL(per_channel=true)`](@ref ProfiledLaplaceNLL). Note the
  factor 2 compared with the Gaussian form.

The ``\chi^2_1`` threshold applies to both. In simulations (location and slope
models, 4000 replicates) 95% intervals covered the true value in 91–94% of the
replicates at ``n = 20``, 93–95% at ``n = 50`` and 95% from ``n = 200``. Both
losses accept `transform` like the Gaussian ones.

## Transformed observations

Noise that grows with the signal is often modeled as Gaussian on a transformed
scale, ``g(y_{k,t}) \sim \mathcal N(g(\hat y_{k,t}(\theta)), \sigma_k^2)``.
All four likelihoods accept `transform = :log`, `:log1p`,
`:sqrt` or [`BoxCox(λ)`](@ref BoxCox), applied to both simulation and data:

```julia
loss = ProfiledGaussianNLL(per_channel=true, transform=:log)
```

The ``-2 \log L`` of the original data contains the additional Jacobian term
``-2 \sum \log |g'(y_{k,t})|``. It depends only on the data, so it cancels in
every profile difference and is omitted. It matters only when likelihoods under
different transforms are compared. Values outside the domain of ``g`` (for
example zeros with `:log`) make the loss infinite; use `:log1p` for counts that
contain zeros. Missing observations (`NaN`) are skipped by all built-in losses.

[`GaussianLogNLL(σ)`](@ref GaussianLogNLL) is the known-``\sigma`` log-scale
loss used in earlier versions; it clamps values below 1 to 1.

## Which losses get the ``\chi^2`` threshold

| Loss | ``-2 \log L``? | Threshold |
| :--- | :--- | :--- |
| `GaussianNLL(σ)` with the correct ``\sigma`` | yes | ``\chi^2_1`` (default) |
| `ProfiledGaussianNLL` (shared or per channel) | yes | ``\chi^2_1`` (default) |
| either of them with `transform` | yes (Jacobian is constant) | ``\chi^2_1`` (default) |
| raw SSE or MSE, ``\sigma \ne 1`` | no | use `ProfiledGaussianNLL` instead |
| SSE with weights other than ``1/\sigma_k^2`` | no | use `ProfiledGaussianNLL(per_channel=true)` |
| squared relative errors ``\sum (r/\hat y)^2`` | no (a ``\theta``-dependent ``\log \hat y`` term is missing) | use `transform = :log` instead |
| `LaplaceNLL(b)` with the correct ``b``, `ProfiledLaplaceNLL` | yes | ``\chi^2_1`` (default) |
| L1 loss ``\sum \lvert r \rvert`` without a scale | no | use `ProfiledLaplaceNLL` instead |
| `LaplaceLogLikelihood(b)` | ``-\log L``, half the ``-2 \log L`` | `delta = 3.8415/2` if ``b`` is correct |
| other custom losses | unknown | supply `delta` or `threshold` |

[`chi2_calibrated(loss)`](@ref chi2_calibrated) returns `true` for the Gaussian
and Laplace losses, `false` for `LaplaceLogLikelihood`, and `nothing` for plain
functions.
Profiling a loss marked `false` with the default threshold logs a warning once.
For your own `-2 log L`, declare it with
`CustomLoss(f; chi2_calibrated=true)`. When a problem is defined through an
`objective`, the package cannot inspect the loss and does not warn.

Losses without a likelihood interpretation need a calibrated threshold, for
example from a parametric bootstrap. This is not part of the package yet.

## Confidence level and simultaneous intervals

[`chi2_threshold(df, level)`](@ref chi2_threshold) returns any ``\chi^2``
quantile:

```julia
profile_all_parameters(prob; delta = chi2_threshold(1, 0.99))   # pointwise 99%
profile_all_parameters(prob; delta = chi2_threshold(5, 0.95))   # simultaneous, 5 parameters
```

`df = 1` gives pointwise intervals for each parameter (the default, as in
Data2Dynamics). `df = p` gives intervals that hold simultaneously for all ``p``
parameters.

## Detection with a different loss

If the changepoints were detected with a different loss (for example a raw SSE
or an L1 loss), give the profiling problem the likelihood you want to profile.
With `ProfileOptions(refit_reference=true)` (default), the parameters are
re-estimated under that likelihood, with the changepoints fixed, before any
profile is computed, so ``\hat L`` is its minimum. The changepoint and joint
profiles show whether other changepoint times fit better under the profiling
likelihood.

## Assumptions

All intervals assume a correct error model and independent errors given the
model trajectory. Positively autocorrelated residuals, typical of systematic
model error, reduce the effective number of observations and make the
intervals too narrow.
