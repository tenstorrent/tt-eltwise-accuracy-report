# Findings

**Status: measured.** Every row below is a published result that changed.

_87f9a228a06 → c40b7c5b150_

## Regressions (2)

A scored metric got worse.

| Variant | Moved |
|---|---|
| `bh/bf16/acosh/default` | max_ulp 1.41 → 0.933, mean_ulp 0.596 → 0.57, rounded_frac 0.973 → 0.958 |
| `wh/bf16/acosh/default` | max_ulp 1.41 → 0.933, mean_ulp 0.596 → 0.57, rounded_frac 0.973 → 0.958 |

## Improvements (3)

A scored metric got better.

| Variant | Moved |
|---|---|
| `bh/bf16/logiteps_bw/default` | max_ulp 1.65 → 0.499, mean_ulp 0.729 → 0, rounded_frac 0.975 → 1 |
| `bh/fp32/erfc/default` | max_ulp 2.1e+33 → 1.1e+33, mean_ulp 1.71e+29 → 4.85e+29, ulp_clipped 29691 → 116, rounded_frac 0.329 → 0.929, usable_to — → 3.19e-07 |
| `wh/bf16/logiteps_bw/default` | max_ulp 1.65 → 0.499, mean_ulp 0.729 → 0, rounded_frac 0.975 → 1 |

## Expected (10)

No scored metric got worse on comparable measurements. Either `usable_to` moved, because a different kernel puts the 2 ULP boundary on a neighbouring group; or `n_inputs` moved, which means the swept domain changed and the two runs measure different populations; or a metric is reported here for the first time.

| Variant | Moved |
|---|---|
| `bh/bf16/digamma_bw/default` | usable_to 1 → 0.996 |
| `bh/bf16/expm1_bw/default` | usable_to 33.2 → 33.5 |
| `bh/bf16/lgamma/default` | usable_to 0.414 → 0.412 |
| `bh/bf16/log_sigmoid/default` | usable_to 0.426 → 0.428 |
| `bh/bf16/multigammaln/default` | usable_to 5.55e-17 → 5.59e-17 |
| `bh/bf16/multigammaln_bw/default` | usable_to 5.55e-17 → 5.59e-17 |
| `bh/bf16/polygamma/k4` | usable_to 3.48 → 3.5 |
| `bh/bf16/sigmoid_bw/default` | usable_to 33 → 33.2 |
| `bh/fp32/multigammaln/default` | usable_to 5.59e-17 → 5.55e-17 |
| `bh/fp32/silu_bw/default` | usable_to 2.96e-07 → 2.98e-07 |
