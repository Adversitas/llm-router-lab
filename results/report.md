| policy | operating point | test accuracy | Δ vs 1.5B (95% CI) | cost | saving (95% CI) | share 0.5B / 1.5B |
|---|---|---|---|---|---|---|
| always 0.5B | - | 42.7 | - | 0.320 | - | - |
| always 1.5B | - | 58.7 | - | 1.000 | - | - |
| cascade_maxprob | match_99 (thr 1.00) | 58.7 | +0.0 [+0.0, +0.0] | 1.320 | -32.0 % [-32.0, -32.0] | 0 / 100 % |
| cascade_maxprob | match_97 (thr 0.92) | 57.6 | -1.1 [-1.3, -0.9] | 1.155 | -15.5 % [-16.1, -14.9] | 16 / 84 % |
| cascade_learned | match_99 (thr 0.72) | 58.4 | -0.3 [-0.4, -0.2] | 1.245 | -24.5 % [-25.0, -24.1] | 7 / 93 % |
| cascade_learned | match_97 (thr 0.60) | 57.7 | -1.0 [-1.3, -0.8] | 1.161 | -16.1 % [-16.7, -15.5] | 16 / 84 % |
| oracle (upper bound) | - | 68.3 | - | 0.494 | - | - |
