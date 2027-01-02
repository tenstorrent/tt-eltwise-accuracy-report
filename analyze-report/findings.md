# Findings

**Status: measured.** Every row below is a published result that changed.

_c40b7c5b150 → e92523a8750_

## Regressions (4)

A scored metric got worse.

| Variant | Moved |
|---|---|
| `bh/bf16/floor_div/default` | max_ulp 64 → 129, mean_ulp 42 → 98.8, rounded_frac 0.996 → 0.982 |
| `bh/bf16/lerp/default` | max_ulp 1.77e+03 → 3.24e+04, mean_ulp 39.9 → 82, ulp_clipped 2 → 7 |
| `bh/fp32/lerp/default` | max_ulp 1.46e+08 → 2.87e+08, mean_ulp 9.53e+04 → 1.71e+05, ulp_clipped 3258 → 3683 |
| `wh/bf16/floor_div/default` | max_ulp 64 → 129, mean_ulp 42 → 98.8, rounded_frac 0.996 → 0.982 |

## Improvements (3)

A scored metric got better.

| Variant | Moved |
|---|---|
| `wh/bf16/erfinv/default` | max_ulp 121 → 0.998, mean_ulp 6.34 → 0.751, defects 29424 → 2, rounded_frac 0.391 → 0.516 |
| `wh/fp32/erfinv/default` | max_ulp 7.96e+06 → 185, mean_ulp 2.59e+05 → 61.9, ulp_clipped 2354 → 0, defects 29420 → 0, rounded_frac 0.000202 → 0.000131, usable_to 1.32e-38 → 1.31e-38 |
| `wh/fp32/erfinv_bw/default` | max_ulp 4.98e+05 → 4.62e+03, mean_ulp 1.32e+03 → 13.8, ulp_clipped 332 → 2, rounded_frac 0.914 → 0.934, usable_to 0.000456 → 0.0379 |

## New coverage (2)

Measured here for the first time.

| Variant | Moved |
|---|---|
| `wh/bf16/composite_example/default` | — |
| `wh/fp32/composite_example/default` | — |

## No longer measured (64)

Present in the baseline, absent now.

| Variant | Moved |
|---|---|
| `bh/bf16/bias_gelu/default` | — |
| `bh/bf16/eq/default` | — |
| `bh/bf16/ge/default` | — |
| `bh/bf16/gt/default` | — |
| `bh/bf16/ldexp/default` | — |
| `bh/bf16/le/default` | — |
| `bh/bf16/logaddexp/default` | — |
| `bh/bf16/logaddexp2/default` | — |
| `bh/bf16/logical_and/default` | — |
| `bh/bf16/logical_or/default` | — |
| `bh/bf16/lt/default` | — |
| `bh/bf16/maximum/default` | — |
| `bh/bf16/minimum/default` | — |
| `bh/bf16/ne/default` | — |
| `bh/bf16/remainder/default` | — |
| `bh/bf16/xlogy/default` | — |
| `bh/fp32/bias_gelu/default` | — |
| `bh/fp32/eq/default` | — |
| `bh/fp32/ge/default` | — |
| `bh/fp32/gt/default` | — |
| `bh/fp32/ldexp/default` | — |
| `bh/fp32/le/default` | — |
| `bh/fp32/logaddexp/default` | — |
| `bh/fp32/logaddexp2/default` | — |
| `bh/fp32/logical_and/default` | — |
| `bh/fp32/logical_or/default` | — |
| `bh/fp32/lt/default` | — |
| `bh/fp32/maximum/default` | — |
| `bh/fp32/minimum/default` | — |
| `bh/fp32/ne/default` | — |
| `bh/fp32/remainder/default` | — |
| `bh/fp32/xlogy/default` | — |
| `wh/bf16/bias_gelu/default` | — |
| `wh/bf16/eq/default` | — |
| `wh/bf16/ge/default` | — |
| `wh/bf16/gt/default` | — |
| `wh/bf16/ldexp/default` | — |
| `wh/bf16/le/default` | — |
| `wh/bf16/logaddexp/default` | — |
| `wh/bf16/logaddexp2/default` | — |
| `wh/bf16/logical_and/default` | — |
| `wh/bf16/logical_or/default` | — |
| `wh/bf16/lt/default` | — |
| `wh/bf16/maximum/default` | — |
| `wh/bf16/minimum/default` | — |
| `wh/bf16/ne/default` | — |
| `wh/bf16/remainder/default` | — |
| `wh/bf16/xlogy/default` | — |
| `wh/fp32/bias_gelu/default` | — |
| `wh/fp32/eq/default` | — |
| `wh/fp32/ge/default` | — |
| `wh/fp32/gt/default` | — |
| `wh/fp32/ldexp/default` | — |
| `wh/fp32/le/default` | — |
| `wh/fp32/logaddexp/default` | — |
| `wh/fp32/logaddexp2/default` | — |
| `wh/fp32/logical_and/default` | — |
| `wh/fp32/logical_or/default` | — |
| `wh/fp32/lt/default` | — |
| `wh/fp32/maximum/default` | — |
| `wh/fp32/minimum/default` | — |
| `wh/fp32/ne/default` | — |
| `wh/fp32/remainder/default` | — |
| `wh/fp32/xlogy/default` | — |
