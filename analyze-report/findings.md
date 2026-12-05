# Findings

**Status: measured.** Every row below is a published result that changed.

_bfc3f70fd49 → 87f9a228a06_

## Regressions (11)

A scored metric got worse.

| Variant | Moved |
|---|---|
| `bh/bf16/cosh_bw/default` | mean_ulp 0 → 0.5 |
| `bh/bf16/div_bw/default` | max_ulp 0.498 → 85.3, mean_ulp 0 → 85.3, rounded_frac 1 → 0.957 |
| `bh/bf16/i1/default` | max_ulp 0.858 → 2.6e+03, mean_ulp 0.589 → 37, ulp_clipped 0 → 4, defects 4 → 31120, rounded_frac 0.516 → 0.991, usable_to 2.33e-38 → 88.5 |
| `bh/bf16/tanhshrink/default` | mean_ulp 9.38 → 5.83, rounded_frac 0.981 → 0.966 |
| `wh/bf16/atanh_bw/default` | max_ulp 7.76 → 0.5, mean_ulp 0.885 → 0, defects 0 → 2, rounded_frac 0.835 → 1, usable_to 0.918 → 9.19e+18 |
| `wh/bf16/cosh_bw/default` | mean_ulp 0 → 0.5 |
| `wh/bf16/div_bw/default` | max_ulp 0.498 → 85.3, mean_ulp 0 → 85.3, rounded_frac 1 → 0.97 |
| `wh/bf16/i1/default` | max_ulp 0.858 → 2.6e+03, mean_ulp 0.589 → 37, ulp_clipped 0 → 4, defects 4 → 31120, rounded_frac 0.516 → 0.991, usable_to 2.33e-38 → 88.5 |
| `wh/bf16/log1p_bw/default` | max_ulp 1.42 → 0.5, mean_ulp 0.744 → 0.5, defects 0 → 2, rounded_frac 0.982 → 1, usable_to 8.51e+37 → 8.47e+37 |
| `wh/bf16/log_bw/default` | defects 0 → 2, usable_to 8.51e+37 → 8.47e+37 |
| `wh/bf16/tanhshrink/default` | mean_ulp 9.38 → 5.83, rounded_frac 0.981 → 0.966 |

## Improvements (76)

A scored metric got better.

| Variant | Moved |
|---|---|
| `bh/bf16/acos_bw/default` | max_ulp 2.7 → 0.499, mean_ulp 0.744 → 0, rounded_frac 0.996 → 1, usable_to 0.949 → 0.996 |
| `bh/bf16/asin_bw/default` | max_ulp 2.7 → 0.499, mean_ulp 0.702 → 0, rounded_frac 0.992 → 1, usable_to 0.949 → 0.996 |
| `bh/bf16/asinh/default` | max_ulp 1.32 → 0.886, mean_ulp 0.615 → 0.585, rounded_frac 0.991 → 0.996 |
| `bh/bf16/asinh_bw/default` | max_ulp 1.2 → 0.5, mean_ulp 0.638 → 0.5, rounded_frac 0.954 → 1 |
| `bh/bf16/atanh_bw/default` | max_ulp 7.76 → 0.5, mean_ulp 0.885 → 0, rounded_frac 0.835 → 1, usable_to 0.918 → 9.19e+18 |
| `bh/bf16/celu_bw/default` | max_ulp 0.892 → 0.516, mean_ulp 0.52 → 0.505, rounded_frac 0.994 → 1 |
| `bh/bf16/elu_bw/default` | max_ulp 0.892 → 0.516, mean_ulp 0.52 → 0.505, rounded_frac 0.994 → 1 |
| `bh/bf16/erf/default` | max_ulp 1.06 → 0.73, mean_ulp 0.771 → 0.598, rounded_frac 0.729 → 0.913 |
| `bh/bf16/erf_bw/default` | max_ulp 70.5 → 0.499, mean_ulp 3.04 → 0, rounded_frac 0.975 → 1, usable_to 1.38 → 3.39e+38 |
| `bh/bf16/erfc/default` | max_ulp 3.2e+28 → 0.828, mean_ulp 3.23e+24 → 0.515, ulp_clipped 112 → 0, unflushed 198 → 0, rounded_frac 0.949 → 0.993, usable_to 2.5 → 3.39e+38 |
| `bh/bf16/erfinv_bw/default` | max_ulp 8.91 → 0.501, mean_ulp 1.2 → 0.501, rounded_frac 0.98 → 1, usable_to 0.859 → 0.996 |
| `bh/bf16/exp2_bw/default` | max_ulp 1.89 → 0.5, mean_ulp 0.942 → 0.5, defects 1 → 0, rounded_frac 0.945 → 1, usable_to 128 → 3.39e+38 |
| `bh/bf16/exp_bw/default` | max_ulp 0.892 → 0.5, mean_ulp 0.556 → 0.5, rounded_frac 0.983 → 1 |
| `bh/bf16/expm1_bw/default` | mean_ulp 0.695 → 11, rounded_frac 0.984 → 1, usable_to 33.2 → 33.5 |
| `bh/bf16/hardmish/default` | max_ulp 1 → 0.5, mean_ulp 0.913 → 0, rounded_frac 0.961 → 1 |
| `bh/bf16/hardswish_bw/default` | max_ulp 85.3 → 0.5, mean_ulp 2.1 → 0.5, rounded_frac 0.993 → 1, usable_to 1.12 → 3.39e+38 |
| `bh/bf16/i0_bw/default` | max_ulp 218 → 0.878, mean_ulp 8.58 → 0.592, defects 4 → 0, rounded_frac 0.993 → 0.991, usable_to 2.33e-38 → 91.5 |
| `bh/bf16/log10_bw/default` | max_ulp 1.74 → 0.497, mean_ulp 0.803 → 0, rounded_frac 0.508 → 1 |
| `bh/bf16/log1p_bw/default` | max_ulp 1.42 → 0.5, mean_ulp 0.744 → 0, rounded_frac 0.982 → 1 |
| `bh/bf16/log2_bw/default` | max_ulp 1.51 → 0.498, mean_ulp 0.847 → 0, defects 116 → 0, rounded_frac 0.57 → 1, usable_to — → 1.22e+38 |
| `bh/bf16/log_sigmoid_bw/default` | max_ulp 1.71 → 0.516, mean_ulp 0.722 → 0.436, rounded_frac 0.976 → 1 |
| `bh/bf16/logit_bw/default` | max_ulp 1.65 → 0.499, mean_ulp 0.729 → 0, rounded_frac 0.975 → 1 |
| `bh/bf16/multigammaln_bw/default` | max_ulp 2.38e+06 → 97, mean_ulp 293 → 14.6, ulp_clipped 318 → 0, rounded_frac 0.249 → 0.945, usable_to 5.55e-17 → 5.59e-17 |
| `bh/bf16/reciprocal_bw/default` | max_ulp 1.23 → 0.498, mean_ulp 0.714 → 0, defects 256 → 0, rounded_frac 0.734 → 1, usable_to 5.42e-20 → 9.22e+18 |
| `bh/bf16/rsqrt_bw/default` | max_ulp 3.23 → 0.496, mean_ulp 1.19 → 0, defects 75 → 0, rounded_frac 0.332 → 1, usable_to — → 1.22e+25 |
| `bh/bf16/selu_bw/default` | max_ulp 2.62 → 0.517, mean_ulp 1.06 → 0.507, defects 1 → 0, rounded_frac 0.745 → 1, usable_to 0.00443 → 3.39e+38 |
| `bh/bf16/sigmoid_bw/default` | max_ulp 127 → 47, mean_ulp 12.7 → 5.9, defects 141 → 0, usable_to 12.4 → 33.2 |
| `bh/bf16/silu_bw/default` | max_ulp 285 → 0.5, mean_ulp 1.3 → 0.5, defects 9 → 0, rounded_frac 0.979 → 1, usable_to 0.867 → 3.39e+38 |
| `bh/bf16/sinh_bw/default` | max_ulp 0.501 → 0.5, mean_ulp 0.501 → 0 |
| `bh/bf16/softplus/default` | max_ulp 0.775 → 0.513, mean_ulp 0.556 → 0.504, defects 526 → 0, rounded_frac 0.532 → 1, usable_to 5.03 → 3.39e+38 |
| `bh/bf16/softplus_bw/default` | max_ulp 0.873 → 0.516, mean_ulp 0.522 → 0.436, rounded_frac 0.994 → 1 |
| `bh/bf16/sqrt_bw/default` | max_ulp 1.14 → 0.499, mean_ulp 0.699 → 0, rounded_frac 0.723 → 1 |
| `bh/fp32/hardswish_bw/default` | max_ulp 1.41e+10 → 5.59e+06, mean_ulp 6e+06 → 3.23e+03, ulp_clipped 257 → 2, rounded_frac 0.95 → 0.995, usable_to 0.00133 → 1.12 |
| `bh/fp32/pow/default` | max_ulp 333 → 3.69, mean_ulp 2.35 → 0.8, rounded_frac 0.993 → 0.996 |
| `bh/fp32/rpow/exponent0.5` | max_ulp 0.879 → 0.8, mean_ulp 0.609 → 0.576 |
| `bh/fp32/rpow/exponent1.0` | defects 1536 → 0, usable_to 8.28e+34 → 3.39e+38 |
| `bh/fp32/rpow/exponent2.0` | max_ulp 0.879 → 0.8, mean_ulp 0.609 → 0.576, defects 1536 → 0, rounded_frac 0.996 → 0.997, usable_to 8.28e+34 → 3.39e+38 |
| `bh/fp32/rsqrt_bw/default` | max_ulp 6.21 → 4.11, mean_ulp 4.15 → 3.07, rounded_frac 0.303 → 0.325 |
| `bh/fp32/softplus/default` | max_ulp 8.21e+03 → 2.27, mean_ulp 656 → 1.24, ulp_clipped 52 → 0, defects 5 → 0, rounded_frac 0.49 → 0.964, usable_to — → 0.00938 |
| `wh/bf16/acos_bw/default` | max_ulp 2.7 → 0.499, mean_ulp 0.744 → 0, rounded_frac 0.996 → 1, usable_to 0.949 → 0.996 |
| `wh/bf16/asin_bw/default` | max_ulp 2.7 → 0.499, mean_ulp 0.702 → 0, rounded_frac 0.992 → 1, usable_to 0.949 → 0.996 |
| `wh/bf16/asinh/default` | max_ulp 1.32 → 0.886, mean_ulp 0.619 → 0.585, rounded_frac 0.992 → 0.996 |
| `wh/bf16/asinh_bw/default` | max_ulp 1.2 → 0.5, mean_ulp 0.638 → 0.5, rounded_frac 0.954 → 1 |
| `wh/bf16/celu_bw/default` | max_ulp 0.892 → 0.516, mean_ulp 0.52 → 0.505, rounded_frac 0.994 → 1 |
| `wh/bf16/elu_bw/default` | max_ulp 0.892 → 0.516, mean_ulp 0.52 → 0.505, rounded_frac 0.994 → 1 |
| `wh/bf16/erf/default` | max_ulp 1.06 → 0.73, mean_ulp 0.771 → 0.598, rounded_frac 0.729 → 0.913 |
| `wh/bf16/erf_bw/default` | max_ulp 70.5 → 0.499, mean_ulp 3.04 → 0, rounded_frac 0.975 → 1, usable_to 1.38 → 3.39e+38 |
| `wh/bf16/erfc/default` | max_ulp 3.19e+28 → 0.854, mean_ulp 3.23e+24 → 0.516, ulp_clipped 112 → 0, unflushed 198 → 0, rounded_frac 0.969 → 0.993, usable_to 2.5 → 3.39e+38 |
| `wh/bf16/erfinv_bw/default` | max_ulp 8.91 → 0.501, mean_ulp 1.2 → 0.501, rounded_frac 0.98 → 1, usable_to 0.859 → 0.996 |
| `wh/bf16/exp2_bw/default` | max_ulp 1.89 → 0.5, mean_ulp 0.942 → 0.5, defects 1 → 0, rounded_frac 0.945 → 1, usable_to 128 → 3.39e+38 |
| `wh/bf16/exp_bw/default` | max_ulp 0.892 → 0.5, mean_ulp 0.556 → 0.5, rounded_frac 0.983 → 1 |
| `wh/bf16/expm1_bw/default` | mean_ulp 0.695 → 11, rounded_frac 0.984 → 1 |
| `wh/bf16/hardmish/default` | max_ulp 1 → 0.5, mean_ulp 0.913 → 0, rounded_frac 0.961 → 1 |
| `wh/bf16/hardswish_bw/default` | max_ulp 85.3 → 0.5, mean_ulp 2.1 → 0.5, rounded_frac 0.993 → 1, usable_to 1.12 → 3.39e+38 |
| `wh/bf16/i0_bw/default` | max_ulp 218 → 0.878, mean_ulp 8.58 → 0.592, defects 4 → 0, rounded_frac 0.993 → 0.991, usable_to 2.33e-38 → 91.5 |
| `wh/bf16/log10_bw/default` | max_ulp 1.74 → 0.497, mean_ulp 0.803 → 0, rounded_frac 0.508 → 1 |
| `wh/bf16/log2_bw/default` | max_ulp 1.51 → 0.498, mean_ulp 0.847 → 0, defects 116 → 0, rounded_frac 0.57 → 1, usable_to — → 1.22e+38 |
| `wh/bf16/log_sigmoid_bw/default` | max_ulp 1.71 → 0.516, mean_ulp 0.722 → 0.436, rounded_frac 0.976 → 1 |
| `wh/bf16/logit_bw/default` | max_ulp 1.65 → 0.499, mean_ulp 0.729 → 0, rounded_frac 0.975 → 1 |
| `wh/bf16/multigammaln_bw/default` | max_ulp 2.38e+06 → 97, mean_ulp 293 → 14.6, ulp_clipped 318 → 0, rounded_frac 0.249 → 0.945 |
| `wh/bf16/reciprocal_bw/default` | max_ulp 1.23 → 0.498, mean_ulp 0.714 → 0, defects 254 → 0, rounded_frac 0.734 → 1, usable_to 5.42e-20 → 9.22e+18 |
| `wh/bf16/rsqrt_bw/default` | max_ulp 3.23 → 0.496, mean_ulp 1.19 → 0, defects 75 → 0, rounded_frac 0.332 → 1, usable_to — → 1.22e+25 |
| `wh/bf16/selu_bw/default` | max_ulp 2.62 → 0.517, mean_ulp 1.06 → 0.507, defects 1 → 0, rounded_frac 0.745 → 1, usable_to 0.00443 → 3.39e+38 |
| `wh/bf16/sigmoid_bw/default` | max_ulp 127 → 47, mean_ulp 14.2 → 5.9, defects 141 → 0, usable_to 12.4 → 33 |
| `wh/bf16/silu_bw/default` | max_ulp 285 → 0.5, mean_ulp 1.31 → 0.5, defects 9 → 0, rounded_frac 0.979 → 1, usable_to 0.867 → 3.39e+38 |
| `wh/bf16/softplus/default` | max_ulp 0.775 → 0.521, mean_ulp 0.556 → 0.506, defects 526 → 0, rounded_frac 0.532 → 0.999, usable_to 5.03 → 3.39e+38 |
| `wh/bf16/softplus_bw/default` | max_ulp 0.857 → 0.516, mean_ulp 0.517 → 0.436, rounded_frac 0.994 → 1 |
| `wh/bf16/sqrt_bw/default` | max_ulp 1.14 → 0.499, mean_ulp 0.699 → 0, rounded_frac 0.723 → 1 |
| `wh/bf16/tanh_bw/default` | max_ulp 1.16 → 0.5, mean_ulp 0.525 → 0, rounded_frac 0.997 → 1 |
| `wh/fp32/hardswish_bw/default` | max_ulp 1.41e+10 → 5.59e+06, mean_ulp 6e+06 → 3.23e+03, ulp_clipped 257 → 2, rounded_frac 0.95 → 0.995, usable_to 0.00133 → 1.12 |
| `wh/fp32/pow/default` | max_ulp 324 → 3.69, mean_ulp 2.42 → 0.8, rounded_frac 0.993 → 0.996 |
| `wh/fp32/rpow/exponent0.5` | max_ulp 0.879 → 0.8, mean_ulp 0.609 → 0.576 |
| `wh/fp32/rpow/exponent1.0` | defects 1536 → 0, usable_to 8.28e+34 → 3.39e+38 |
| `wh/fp32/rpow/exponent2.0` | max_ulp 0.879 → 0.8, mean_ulp 0.609 → 0.576, defects 1536 → 0, rounded_frac 0.996 → 0.997, usable_to 8.28e+34 → 3.39e+38 |
| `wh/fp32/rsqrt_bw/default` | max_ulp 6.76 → 4.11, mean_ulp 4.26 → 3.07, rounded_frac 0.3 → 0.325 |
| `wh/fp32/softplus/default` | max_ulp 8.21e+03 → 2.27, mean_ulp 656 → 1.24, ulp_clipped 52 → 0, defects 5 → 0, rounded_frac 0.49 → 0.964, usable_to — → 0.00938 |

## Expected (7)

No scored metric got worse on comparable measurements. Either `usable_to` moved, because a different kernel puts the 2 ULP boundary on a neighbouring group; or `n_inputs` moved, which means the swept domain changed and the two runs measure different populations; or a metric is reported here for the first time.

| Variant | Moved |
|---|---|
| `bh/bf16/digamma_bw/default` | usable_to 1 → 0.996 |
| `bh/bf16/lgamma/default` | usable_to 0.414 → 0.412 |
| `bh/bf16/log_sigmoid/default` | usable_to 0.426 → 0.428 |
| `bh/bf16/multigammaln/default` | usable_to 5.55e-17 → 5.59e-17 |
| `bh/bf16/polygamma/k4` | usable_to 3.48 → 3.5 |
| `bh/fp32/multigammaln/default` | usable_to 5.59e-17 → 5.55e-17 |
| `bh/fp32/silu_bw/default` | usable_to 2.96e-07 → 2.98e-07 |
