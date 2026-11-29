# Pre-registered readings (written 2026-11-28 ~13:25 UTC, before any P1 result existed; do not edit)

- Q1 is unsupported on this dev set if, at E0 and at every E1 sigma, the CI of the paired difference (d)-(b) and (d)-(c) on PA-MPJPE and angle error includes 0 or favours (b)/(c).
- "Prior helps when evidence is weak" is supported only if the (d)-(b) advantage grows monotonically with sigma and/or dropout, with a CI that excludes 0 at the weakest-evidence setting.
- Any between-arm gap smaller than the P3 spread or the minimal detectable difference is reported as "not resolvable by this benchmark".
- For Q2, plot quality vs inclusive CPU time for all arms at E0. Compare the slope of better evidence (mm per px of sigma, from E1) against the slope of more prior compute (mm per second, from the D-Flow budgets) and of more hypotheses (from (e) vs (d)). Describe this descriptively, with no claim beyond this dev set.

Operational definitions fixed at the same time (also before P1 results):

- Paired differences are (first arm) - (second arm) in error units, so negative favours the first arm.
- (b) is `geometric_fit` with 3 updates and the default anchor 0.01; (c) is the `pose_only` checkpoint (the `one_step` arm failed its gate and is reported only as a secondary row); (d) is body-only D-Flow, seed 0. The primary (d) budget for the Q1 readings is the largest one run on every error setting.
- D-Flow budget labels follow the frozen driver's naming `pose_rfm_{updates}x{steps}`: 20x2 = 20 source updates through a 2-step Euler solve. The task text calls these "steps x updates"; the cached arms `pose_rfm_20x2`, `pose_rfm_50x2`, `pose_rfm_100x4`, `pose_rfm_100x20` are the ones meant.
- CIs: percentile 95% intervals from 10,000 bootstrap resamples of the 11 sequences (seed 20261128), statistic = mean over resampled images.
