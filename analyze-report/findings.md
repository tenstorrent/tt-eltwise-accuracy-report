# Findings

**Status: measured.** Every row below is a published result that changed.

_87f9a228a06 → 87f9a228a06_

## Expected (10)

No scored metric got worse on comparable measurements. Either `usable_to` moved, because a different kernel puts the 2 ULP boundary on a neighbouring group; or `n_inputs` moved, which means the swept domain changed and the two runs measure different populations; or a metric is reported here for the first time.

| Variant | Moved |
|---|---|
| `bh/bf16/digamma_bw/default` | usable_to 0.996 → 1 |
| `bh/bf16/expm1_bw/default` | usable_to 33.5 → 33.2 |
| `bh/bf16/lgamma/default` | usable_to 0.412 → 0.414 |
| `bh/bf16/log_sigmoid/default` | usable_to 0.428 → 0.426 |
| `bh/bf16/multigammaln/default` | usable_to 5.59e-17 → 5.55e-17 |
| `bh/bf16/multigammaln_bw/default` | usable_to 5.59e-17 → 5.55e-17 |
| `bh/bf16/polygamma/k4` | usable_to 3.5 → 3.48 |
| `bh/bf16/sigmoid_bw/default` | usable_to 33.2 → 33 |
| `bh/fp32/multigammaln/default` | usable_to 5.55e-17 → 5.59e-17 |
| `bh/fp32/silu_bw/default` | usable_to 2.98e-07 → 2.96e-07 |
