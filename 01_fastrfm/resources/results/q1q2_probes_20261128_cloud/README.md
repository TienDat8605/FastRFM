# FastRFM Q1/Q2 cheap probes (dev set, CPU) — 2026-11-28

**Development-only evidence.** 44 cached 3DPW-validation images (11 sequences), CPU, one machine, one run. Nothing here is a held-out result. Three kinds of statement are kept apart: **[measured]** local results from this run, **[cached]** numbers from the frozen GPU benchmark `fastrfm_one_step_dev_20261118T0435Z`, and **[hypothesis]** untested explanations.

Unit tests, byte-identity checks and finite outputs in this directory are **software verification, not scientific evidence**.

## Questions

- **Q1.** When does a pose prior add information beyond the image evidence and a strong regressor?
- **Q2.** Under a fixed latency budget, which buys more accuracy: compute spent on the prior, on better evidence, on more hypotheses, or on selecting among them?

## Pre-registered readings

Committed as `PREREGISTERED_READINGS.md` in commit `57bb608` before the P1 grid was started (the first P1 row was written after that commit; the "~13:25 UTC" in that file's title is an inaccurate clock note and was left unedited, the commit timestamp is authoritative). Verbatim:

- Q1 is unsupported on this dev set if, at E0 and at every E1 sigma, the CI of the paired difference (d)-(b) and (d)-(c) on PA-MPJPE and angle error includes 0 or favours (b)/(c).
- "Prior helps when evidence is weak" is supported only if the (d)-(b) advantage grows monotonically with sigma and/or dropout, with a CI that excludes 0 at the weakest-evidence setting.
- Any between-arm gap smaller than the P3 spread or the minimal detectable difference is reported as "not resolvable by this benchmark".
- For Q2, plot quality vs inclusive CPU time for all arms at E0. Compare the slope of better evidence (mm per px of sigma, from E1) against the slope of more prior compute (mm per second, from the D-Flow budgets) and of more hypotheses (from (e) vs (d)). Describe this descriptively, with no claim beyond this dev set.

Operational definitions fixed in the same commit: differences are (first) − (second), negative favours the first arm; (b) = `geometric_fit`, 3 updates, anchor 0.01; (c) = `pose_only`; (d) = body-only D-Flow, seed 0, primary budget = the largest one run on every setting (`100x4`); budget labels follow the frozen driver, `pose_rfm_{updates}x{steps}`.

## Readings

| question | reading | basis |
|---|---|---|
| Q1: does the PoseRFM prior (body-only D-Flow) add information beyond evidence + regressor? | **Unsupported on this dev set** (pre-registered rule met) | [measured] At E0 and every E1 sigma, (d)−(b) and (d)−(c) have CIs that include 0 or favour (b)/(c), for PA-MPJPE and for angle error. D-Flow is never favoured. |
| "Prior helps when evidence is weak" | **Unsupported** | [measured] The (d)−(b) gap moves against D-Flow as dropout grows (PA-MPJPE +8.4, +28.1, +41.5 mm at p = 0, 0.3, 0.6); no monotone advantage in sigma. |
| Q2: which compute buys accuracy under a latency budget? | **Not resolvable in favour of any compute spend; descriptively, none of the four paid off here** | [measured] The two ~1 ms arms (passthrough, learned correction) have the lowest error at every setting. More D-Flow updates/steps is not monotone, K = 4 with reprojection selection does not beat K = 1, and synthetic evidence quality moves every arm by less than 0.5 mm per px. The oracle best-of-4 is 9–11 mm better than K = 1, so selection, not hypothesis generation, is where the K-seed budget is lost, but even the oracle stays above passthrough. |
| Is the benchmark able to rank the close arms? | **No** for cliff vs pose_only vs one_step vs (cached) full_native | [measured] gaps of 0.3–1.6 mm against minimal detectable differences of 2–7.5 mm and ranking flips under median reduction. |

What limits these readings is listed under "What this does and does not show". The two most important limits: `full_native` (the only cached D-Flow arm that matched the regressor) was **not** regenerated, and the oracle-derived E1/E2 keypoints are **not camera-consistent** with the evidence, so "sigma = 0" is not perfect evidence for fitters that cannot move the camera.

## P0. Reproduction gate — PASSED [measured]

All six arms reproduce the cached per-image metrics on CPU from `validation.pt` with the frozen driver's metric code.

| arm | tolerance mm | max abs per-image diff mm (PA-MPJPE / PA-MPVPE / MPJPE) | CPU mean PA-MPJPE | cached GPU mean PA-MPJPE | median CPU s (cached evidence to mesh) | pass |
|---|---|---|---|---|---|---|
| cliff | 0.05 | 0.0000 / 0.0001 / 0.0000 | 54.74 | 54.74 | 0.0026 | True |
| geometry_1 | 0.05 | 0.0045 / 0.0061 / 0.0058 | 81.16 | 81.16 | 0.0369 | True |
| geometry_2 | 0.05 | 0.0217 / 0.0149 / 0.0140 | 73.67 | 73.67 | 0.0689 | True |
| geometry_3 | 0.05 | 0.0080 / 0.0130 / 0.0083 | 68.40 | 68.40 | 0.1148 | True |
| pose_only | 0.5 | 0.0000 / 0.0002 / 0.0000 | 53.46 | 53.46 | 0.0028 | True |
| one_step | 0.5 | 0.0001 / 0.0001 / 0.0000 | 53.77 | 53.77 | 0.0028 | True |

`low_confidence_mpjpe` is undefined (no masked or low-confidence detector-mapped joint) for all 44 images at E0, in both the cached rows and this run. Cached latencies were not reproduced; the CPU times above start from cached evidence and exclude detection and CLIFF, so they are not comparable with the cached L4 RGB-to-mesh latencies (0.098–24 s).

## P1. Prior choice × keypoint error model [measured]

Arms: (a) passthrough; (b) `geometric_fit`, 3 updates, anchor 0.01 / 0.1 / 1.0; (c) `pose_only` and `one_step` checkpoints; (d) body-only PoseRFM D-Flow, seed 0, budgets 20x2, 50x2, 100x4 (and 100x20 at E0 only); (e) K = 4 source seeds at 20x2 and 50x2, selected by the adapter's own reprojection objective. `ORACLE_UPPER_BOUND_*` picks the best of the 4 by PA-MPJPE using ground truth; it is **not a method**.

Settings: E0 = real cached detector keypoints (44 images, 11 sequences). E1 = **oracle-derived synthetic evidence**, target joints projected with the evidence camera plus Gaussian noise sigma 0/5/10/20 px, cached mask kept, confidence 1. E2 = E1 at sigma 10 plus limb dropout p = 0.3/0.6. E1/E2 use 40 images, 10 sequences (see deviations). E1 measures sensitivity to evidence quality and is not a realistic detector.

### E0, all arms

| arm | PA-MPJPE mean [95% CI] | median | MPJPE | PA-MPVPE | angle deg [95% CI] | angle observed / hidden | reproj RMS px | median s | p90 s | fit s | decode+FK+mesh s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a_passthrough | 54.7 [44.2, 67.2] | 41.5 | 92.4 | 69.9 | 18.1 [16.4, 20.1] | 20.7 / 14.8 | 61.9 | 0.001 | 0.002 | 0.000 | 0.0014 |
| b_geom3_anchor0.01 | 68.4 [57.2, 80.9] | 60.6 | 108.5 | 82.5 | 21.2 [19.5, 23.0] | 26.0 / 14.8 | 40.4 | 0.049 | 0.068 | 0.048 | 0.0010 |
| b_geom3_anchor0.1 | 86.2 [74.2, 97.6] | 79.4 | 123.0 | 94.5 | 23.2 [21.8, 24.7] | 29.5 / 14.8 | 29.8 | 0.049 | 0.070 | 0.048 | 0.0010 |
| b_geom3_anchor1 | 82.6 [72.0, 93.9] | 71.4 | 122.9 | 97.9 | 21.2 [19.6, 22.9] | 26.0 / 14.8 | 29.7 | 0.047 | 0.080 | 0.046 | 0.0010 |
| c_pose_only | 53.5 [42.3, 66.6] | 46.4 | 82.5 | 69.1 | 14.1 [12.6, 15.6] | 16.5 / 10.9 | 59.0 | 0.001 | 0.002 | 0.000 | 0.0010 |
| c_one_step | 53.8 [42.6, 66.8] | 46.9 | 82.3 | 69.7 | 14.1 [12.6, 15.6] | 16.5 / 10.9 | 59.2 | 0.001 | 0.002 | 0.000 | 0.0010 |
| d_rfm_20x2 | 75.6 [66.1, 86.1] | 65.4 | 109.5 | 96.2 | 19.6 [18.3, 21.0] | 25.2 / 12.1 | 56.1 | 0.296 | 0.432 | 0.295 | 0.0010 |
| d_rfm_50x2 | 80.1 [69.3, 92.3] | 66.7 | 121.4 | 91.6 | 22.2 [20.7, 23.8] | 27.6 / 15.1 | 36.9 | 0.729 | 0.930 | 0.728 | 0.0010 |
| d_rfm_100x4 | 87.3 [76.1, 98.6] | 77.6 | 125.2 | 100.9 | 22.5 [20.7, 24.7] | 27.3 / 16.2 | 31.9 | 1.921 | 2.341 | 1.920 | 0.0010 |
| d_rfm_100x20 | 75.2 [64.6, 85.9] | 65.4 | 111.8 | 99.5 | 20.8 [19.1, 22.7] | 25.9 / 14.1 | 43.0 | 5.808 | 7.175 | 5.807 | 0.0010 |
| e_rfm_20x2_K4_select | 78.5 [68.8, 88.9] | 71.7 | 117.8 | 96.4 | 20.7 [19.0, 22.3] | 26.8 / 12.4 | 50.9 | 1.198 | 1.461 | 1.197 | 0.0010 |
| ORACLE_UPPER_BOUND_rfm_20x2_K4 | 66.6 [59.7, 74.0] | 59.2 | 103.4 | 88.4 | 19.7 [18.4, 21.2] | 24.8 / 13.0 | 56.2 | 1.198 | 1.461 | 1.197 | 0.0010 |
| e_rfm_50x2_K4_select | 84.0 [74.6, 93.8] | 79.2 | 124.9 | 93.5 | 23.3 [21.6, 25.0] | 29.4 / 15.3 | 31.6 | 2.934 | 3.758 | 2.933 | 0.0010 |
| ORACLE_UPPER_BOUND_rfm_50x2_K4 | 69.5 [60.5, 80.1] | 59.3 | 113.4 | 81.4 | 21.7 [20.0, 23.4] | 26.1 / 15.8 | 37.4 | 2.934 | 3.760 | 2.933 | 0.0010 |

![quality vs CPU time](p1_grid/quality_vs_cpu_time_E0.png)

Times are inclusive per image from cached evidence: preparation (evidence copy / synthetic keypoints, < 1 ms), fitting, and decoding + FK + mesh (one SMPL forward). (e) rows and the oracle row carry the summed time of all K fits plus selection. P1 ran alone on the machine.

### Mean PA-MPJPE (mm) by setting

| arm | E0 | E1_s0 | E1_s5 | E1_s10 | E1_s20 | E2_p0.3 | E2_p0.6 |
|---|---|---|---|---|---|---|---|
| a_passthrough | 54.7 | 54.1 | 54.1 | 54.1 | 54.1 | 54.1 | 54.1 |
| b_geom3_anchor0.01 | 68.4 | 67.9 | 69.0 | 74.2 | 75.0 | 68.4 | 73.7 |
| b_geom3_anchor0.1 | 86.2 | 97.0 | 96.1 | 96.1 | 100.6 | 90.3 | 88.9 |
| b_geom3_anchor1 | 82.6 | 83.9 | 85.4 | 86.6 | 86.6 | 85.8 | 85.9 |
| c_pose_only | 53.5 | 53.0 | 53.0 | 53.0 | 53.0 | 53.0 | 53.0 |
| c_one_step | 53.8 | 53.3 | 53.3 | 53.3 | 53.3 | 53.3 | 52.9 |
| d_rfm_20x2 | 75.6 | 79.8 | 80.9 | 80.6 | 84.0 | 81.6 | 90.8 |
| d_rfm_50x2 | 80.1 | 78.7 | 81.0 | 82.2 | 87.1 | 89.0 | 108.9 |
| d_rfm_100x4 | 87.3 | 84.1 | 84.4 | 82.7 | 90.1 | 96.5 | 115.2 |
| d_rfm_100x20 | 75.2 | not run | not run | not run | not run | not run | not run |
| e_rfm_20x2_K4_select | 78.5 | 80.4 | 80.8 | 82.0 | 83.8 | 85.9 | 93.5 |
| ORACLE_UPPER_BOUND_rfm_20x2_K4 | 66.6 | 72.7 | 72.7 | 72.4 | 73.8 | 74.4 | 81.4 |
| e_rfm_50x2_K4_select | 84.0 | 83.5 | 83.7 | 84.3 | 88.9 | 93.1 | 105.7 |
| ORACLE_UPPER_BOUND_rfm_50x2_K4 | 69.5 | 70.8 | 72.4 | 71.4 | 75.9 | 78.7 | 95.8 |

### Mean joint-angle error (deg, joints 1..21) by setting

| arm | E0 | E1_s0 | E1_s5 | E1_s10 | E1_s20 | E2_p0.3 | E2_p0.6 |
|---|---|---|---|---|---|---|---|
| a_passthrough | 18.1 | 18.2 | 18.2 | 18.2 | 18.2 | 18.2 | 18.2 |
| b_geom3_anchor0.01 | 21.2 | 22.2 | 22.3 | 22.7 | 22.2 | 20.1 | 19.7 |
| b_geom3_anchor0.1 | 23.2 | 25.6 | 25.7 | 25.4 | 26.4 | 22.3 | 20.9 |
| b_geom3_anchor1 | 21.2 | 22.6 | 22.6 | 22.7 | 23.3 | 21.1 | 20.2 |
| c_pose_only | 14.1 | 14.0 | 14.0 | 14.0 | 14.0 | 14.0 | 14.0 |
| c_one_step | 14.1 | 14.1 | 14.1 | 14.1 | 14.1 | 14.1 | 14.1 |
| d_rfm_20x2 | 19.6 | 20.3 | 20.3 | 20.4 | 20.0 | 19.9 | 20.9 |
| d_rfm_50x2 | 22.2 | 22.8 | 23.0 | 22.7 | 23.2 | 22.7 | 24.0 |
| d_rfm_100x4 | 22.5 | 25.0 | 25.2 | 25.0 | 25.9 | 24.8 | 25.7 |
| d_rfm_100x20 | 20.8 | not run | not run | not run | not run | not run | not run |
| e_rfm_20x2_K4_select | 20.7 | 20.4 | 20.3 | 20.4 | 20.1 | 20.6 | 21.0 |
| ORACLE_UPPER_BOUND_rfm_20x2_K4 | 19.7 | 20.1 | 20.1 | 20.2 | 20.0 | 20.1 | 20.5 |
| e_rfm_50x2_K4_select | 23.3 | 23.7 | 23.7 | 23.7 | 23.9 | 24.1 | 25.1 |
| ORACLE_UPPER_BOUND_rfm_50x2_K4 | 21.7 | 22.5 | 23.0 | 22.5 | 22.6 | 22.9 | 23.3 |

### Mean joint-angle error on hidden/dropped joints (deg)

| arm | E0 | E1_s0 | E1_s5 | E1_s10 | E1_s20 | E2_p0.3 | E2_p0.6 |
|---|---|---|---|---|---|---|---|
| a_passthrough | 14.8 | 15.2 | 15.2 | 15.2 | 15.2 | 16.0 | 16.7 |
| b_geom3_anchor0.01 | 14.8 | 15.2 | 15.2 | 15.2 | 15.2 | 16.1 | 16.8 |
| b_geom3_anchor0.1 | 14.8 | 15.2 | 15.2 | 15.2 | 15.2 | 16.2 | 16.8 |
| b_geom3_anchor1 | 14.8 | 15.2 | 15.2 | 15.2 | 15.2 | 16.2 | 16.8 |
| c_pose_only | 10.9 | 10.9 | 10.9 | 10.9 | 10.9 | 12.0 | 12.7 |
| c_one_step | 10.9 | 11.0 | 11.0 | 11.0 | 11.0 | 12.0 | 12.7 |
| d_rfm_20x2 | 12.1 | 13.2 | 13.2 | 13.2 | 13.1 | 15.9 | 18.2 |
| d_rfm_50x2 | 15.1 | 17.5 | 17.8 | 17.9 | 18.1 | 20.3 | 22.0 |
| d_rfm_100x4 | 16.2 | 20.5 | 20.8 | 20.7 | 21.5 | 22.5 | 24.2 |
| d_rfm_100x20 | 14.1 | not run | not run | not run | not run | not run | not run |
| e_rfm_20x2_K4_select | 12.4 | 13.7 | 13.6 | 13.4 | 13.4 | 16.7 | 18.1 |
| ORACLE_UPPER_BOUND_rfm_20x2_K4 | 13.0 | 13.4 | 13.4 | 13.5 | 13.4 | 16.1 | 17.8 |
| e_rfm_50x2_K4_select | 15.3 | 18.3 | 18.3 | 18.3 | 18.9 | 21.4 | 23.3 |
| ORACLE_UPPER_BOUND_rfm_50x2_K4 | 15.8 | 18.0 | 18.8 | 18.3 | 17.7 | 20.7 | 21.4 |

### Mean pelvis-relative MPJPE (mm)

| arm | E0 | E1_s0 | E1_s5 | E1_s10 | E1_s20 | E2_p0.3 | E2_p0.6 |
|---|---|---|---|---|---|---|---|
| a_passthrough | 92.4 | 93.0 | 93.0 | 93.0 | 93.0 | 93.0 | 93.0 |
| b_geom3_anchor0.01 | 108.5 | 101.8 | 101.2 | 109.6 | 109.1 | 102.4 | 102.2 |
| b_geom3_anchor0.1 | 123.0 | 125.2 | 124.4 | 124.1 | 125.4 | 119.8 | 113.1 |
| b_geom3_anchor1 | 122.9 | 118.5 | 119.7 | 119.3 | 118.5 | 117.1 | 111.9 |
| c_pose_only | 82.5 | 83.1 | 83.1 | 83.1 | 83.1 | 83.1 | 83.1 |
| c_one_step | 82.3 | 82.8 | 82.7 | 82.8 | 82.8 | 82.8 | 82.8 |
| d_rfm_20x2 | 109.5 | 114.2 | 115.2 | 113.6 | 116.5 | 117.0 | 127.1 |
| d_rfm_50x2 | 121.4 | 116.8 | 119.4 | 115.5 | 120.3 | 125.1 | 141.8 |
| d_rfm_100x4 | 125.2 | 123.0 | 122.7 | 123.1 | 126.9 | 133.7 | 146.0 |
| d_rfm_100x20 | 111.8 | not run | not run | not run | not run | not run | not run |
| e_rfm_20x2_K4_select | 117.8 | 117.8 | 116.6 | 119.6 | 116.7 | 124.5 | 130.2 |
| ORACLE_UPPER_BOUND_rfm_20x2_K4 | 103.4 | 109.9 | 109.8 | 109.2 | 108.6 | 111.3 | 119.9 |
| e_rfm_50x2_K4_select | 124.9 | 124.1 | 124.0 | 121.8 | 124.6 | 133.8 | 141.1 |
| ORACLE_UPPER_BOUND_rfm_50x2_K4 | 113.4 | 108.0 | 110.8 | 109.3 | 113.6 | 120.8 | 129.9 |

### Mean low-confidence MPJPE (mm; defined only where a mapped joint is masked, i.e. E2)

| arm | E0 | E1_s0 | E1_s5 | E1_s10 | E1_s20 | E2_p0.3 | E2_p0.6 |
|---|---|---|---|---|---|---|---|
| a_passthrough | n/a | n/a | n/a | n/a | n/a | 128.9 | 126.7 |
| b_geom3_anchor0.01 | n/a | n/a | n/a | n/a | n/a | 161.4 | 139.1 |
| b_geom3_anchor0.1 | n/a | n/a | n/a | n/a | n/a | 189.1 | 156.1 |
| b_geom3_anchor1 | n/a | n/a | n/a | n/a | n/a | 183.0 | 153.8 |
| c_pose_only | n/a | n/a | n/a | n/a | n/a | 126.7 | 114.3 |
| c_one_step | n/a | n/a | n/a | n/a | n/a | 127.1 | 113.8 |
| d_rfm_20x2 | n/a | n/a | n/a | n/a | n/a | 179.1 | 191.6 |
| d_rfm_50x2 | n/a | n/a | n/a | n/a | n/a | 225.9 | 236.7 |
| d_rfm_100x4 | n/a | n/a | n/a | n/a | n/a | 242.1 | 241.0 |
| d_rfm_100x20 | n/a | not run | not run | not run | not run | not run | not run |
| e_rfm_20x2_K4_select | n/a | n/a | n/a | n/a | n/a | 197.9 | 194.8 |
| ORACLE_UPPER_BOUND_rfm_20x2_K4 | n/a | n/a | n/a | n/a | n/a | 174.7 | 177.4 |
| e_rfm_50x2_K4_select | n/a | n/a | n/a | n/a | n/a | 235.1 | 240.5 |
| ORACLE_UPPER_BOUND_rfm_50x2_K4 | n/a | n/a | n/a | n/a | n/a | 205.5 | 210.2 |

![arms by setting](p1_grid/arms_by_setting.png)

### Paired differences, PA-MPJPE (mm), 95% sequence-bootstrap CI

| comparison | setting | first | second | n | mean diff [95% CI] | reading |
|---|---|---|---|---|---|---|
| (d)-(b) primary | E0 | d_rfm_100x4 | b_geom3_anchor0.01 | 44 | 18.94 [10.54, 28.50] | favours second |
| (d)-(b) primary | E1_s0 | d_rfm_100x4 | b_geom3_anchor0.01 | 40 | 16.22 [1.39, 29.65] | favours second |
| (d)-(b) primary | E1_s5 | d_rfm_100x4 | b_geom3_anchor0.01 | 40 | 15.37 [-1.70, 29.03] | CI includes 0 |
| (d)-(b) primary | E1_s10 | d_rfm_100x4 | b_geom3_anchor0.01 | 40 | 8.44 [-7.12, 22.60] | CI includes 0 |
| (d)-(b) primary | E1_s20 | d_rfm_100x4 | b_geom3_anchor0.01 | 40 | 15.03 [-1.68, 30.53] | CI includes 0 |
| (d)-(b) primary | E2_p0.3 | d_rfm_100x4 | b_geom3_anchor0.01 | 40 | 28.12 [16.88, 40.27] | favours second |
| (d)-(b) primary | E2_p0.6 | d_rfm_100x4 | b_geom3_anchor0.01 | 40 | 41.46 [25.90, 60.91] | favours second |
| (d)-(c) primary | E0 | d_rfm_100x4 | c_pose_only | 44 | 33.88 [24.25, 44.46] | favours second |
| (d)-(c) primary | E1_s0 | d_rfm_100x4 | c_pose_only | 40 | 31.06 [19.25, 43.58] | favours second |
| (d)-(c) primary | E1_s5 | d_rfm_100x4 | c_pose_only | 40 | 31.35 [20.22, 42.72] | favours second |
| (d)-(c) primary | E1_s10 | d_rfm_100x4 | c_pose_only | 40 | 29.66 [18.05, 42.60] | favours second |
| (d)-(c) primary | E1_s20 | d_rfm_100x4 | c_pose_only | 40 | 37.05 [25.92, 46.88] | favours second |
| (d)-(c) primary | E2_p0.3 | d_rfm_100x4 | c_pose_only | 40 | 43.54 [29.18, 59.04] | favours second |
| (d)-(c) primary | E2_p0.6 | d_rfm_100x4 | c_pose_only | 40 | 62.16 [46.05, 79.48] | favours second |
| (c)-(b) primary | E0 | c_pose_only | b_geom3_anchor0.01 | 44 | -14.94 [-21.09, -9.97] | favours first |
| (c)-(b) primary | E1_s0 | c_pose_only | b_geom3_anchor0.01 | 40 | -14.84 [-28.33, -4.98] | favours first |
| (c)-(b) primary | E1_s5 | c_pose_only | b_geom3_anchor0.01 | 40 | -15.98 [-31.24, -4.57] | favours first |
| (c)-(b) primary | E1_s10 | c_pose_only | b_geom3_anchor0.01 | 40 | -21.22 [-36.11, -10.07] | favours first |
| (c)-(b) primary | E1_s20 | c_pose_only | b_geom3_anchor0.01 | 40 | -22.02 [-35.15, -10.44] | favours first |
| (c)-(b) primary | E2_p0.3 | c_pose_only | b_geom3_anchor0.01 | 40 | -15.42 [-24.12, -7.99] | favours first |
| (c)-(b) primary | E2_p0.6 | c_pose_only | b_geom3_anchor0.01 | 40 | -20.70 [-31.30, -11.47] | favours first |

### Paired differences, joint-angle error (deg)

| comparison | setting | first | second | n | mean diff [95% CI] | reading |
|---|---|---|---|---|---|---|
| (d)-(b) primary | E0 | d_rfm_100x4 | b_geom3_anchor0.01 | 44 | 1.37 [-0.27, 3.16] | CI includes 0 |
| (d)-(b) primary | E1_s0 | d_rfm_100x4 | b_geom3_anchor0.01 | 40 | 2.81 [0.80, 4.98] | favours second |
| (d)-(b) primary | E1_s5 | d_rfm_100x4 | b_geom3_anchor0.01 | 40 | 2.89 [0.39, 5.61] | favours second |
| (d)-(b) primary | E1_s10 | d_rfm_100x4 | b_geom3_anchor0.01 | 40 | 2.25 [-0.33, 5.00] | CI includes 0 |
| (d)-(b) primary | E1_s20 | d_rfm_100x4 | b_geom3_anchor0.01 | 40 | 3.68 [0.63, 6.14] | favours second |
| (d)-(b) primary | E2_p0.3 | d_rfm_100x4 | b_geom3_anchor0.01 | 40 | 4.70 [2.94, 6.66] | favours second |
| (d)-(b) primary | E2_p0.6 | d_rfm_100x4 | b_geom3_anchor0.01 | 40 | 6.05 [3.85, 8.27] | favours second |
| (d)-(c) primary | E0 | d_rfm_100x4 | c_pose_only | 44 | 8.48 [6.87, 10.34] | favours second |
| (d)-(c) primary | E1_s0 | d_rfm_100x4 | c_pose_only | 40 | 11.00 [9.31, 12.86] | favours second |
| (d)-(c) primary | E1_s5 | d_rfm_100x4 | c_pose_only | 40 | 11.18 [9.55, 12.86] | favours second |
| (d)-(c) primary | E1_s10 | d_rfm_100x4 | c_pose_only | 40 | 10.94 [8.99, 13.03] | favours second |
| (d)-(c) primary | E1_s20 | d_rfm_100x4 | c_pose_only | 40 | 11.85 [10.28, 13.64] | favours second |
| (d)-(c) primary | E2_p0.3 | d_rfm_100x4 | c_pose_only | 40 | 10.79 [8.81, 12.89] | favours second |
| (d)-(c) primary | E2_p0.6 | d_rfm_100x4 | c_pose_only | 40 | 11.71 [9.47, 14.18] | favours second |
| (c)-(b) primary | E0 | c_pose_only | b_geom3_anchor0.01 | 44 | -7.10 [-8.02, -6.13] | favours first |
| (c)-(b) primary | E1_s0 | c_pose_only | b_geom3_anchor0.01 | 40 | -8.19 [-10.93, -5.84] | favours first |
| (c)-(b) primary | E1_s5 | c_pose_only | b_geom3_anchor0.01 | 40 | -8.29 [-11.21, -5.71] | favours first |
| (c)-(b) primary | E1_s10 | c_pose_only | b_geom3_anchor0.01 | 40 | -8.69 [-11.90, -5.91] | favours first |
| (c)-(b) primary | E1_s20 | c_pose_only | b_geom3_anchor0.01 | 40 | -8.17 [-10.97, -5.79] | favours first |
| (c)-(b) primary | E2_p0.3 | c_pose_only | b_geom3_anchor0.01 | 40 | -6.09 [-7.17, -5.01] | favours first |
| (c)-(b) primary | E2_p0.6 | c_pose_only | b_geom3_anchor0.01 | 40 | -5.66 [-6.49, -4.74] | favours first |

![paired differences](p1_grid/paired_differences.png)

### (e) K = 4 with reprojection selection vs (d) single seed, PA-MPJPE (mm)

| comparison | setting | first | second | n | mean diff [95% CI] | reading |
|---|---|---|---|---|---|---|
| (e)-(d) matched budget | E0 | e_rfm_20x2_K4_select | d_rfm_20x2 | 44 | 2.93 [-1.05, 7.99] | CI includes 0 |
| (e)-(d) matched budget | E0 | e_rfm_50x2_K4_select | d_rfm_50x2 | 44 | 3.88 [-1.57, 8.54] | CI includes 0 |
| (e)-(d) matched budget | E1_s0 | e_rfm_20x2_K4_select | d_rfm_20x2 | 40 | 0.53 [-4.29, 4.74] | CI includes 0 |
| (e)-(d) matched budget | E1_s0 | e_rfm_50x2_K4_select | d_rfm_50x2 | 40 | 4.79 [-1.49, 11.53] | CI includes 0 |
| (e)-(d) matched budget | E1_s5 | e_rfm_20x2_K4_select | d_rfm_20x2 | 40 | -0.05 [-4.98, 4.38] | CI includes 0 |
| (e)-(d) matched budget | E1_s5 | e_rfm_50x2_K4_select | d_rfm_50x2 | 40 | 2.73 [-3.43, 9.14] | CI includes 0 |
| (e)-(d) matched budget | E1_s10 | e_rfm_20x2_K4_select | d_rfm_20x2 | 40 | 1.44 [-3.65, 5.71] | CI includes 0 |
| (e)-(d) matched budget | E1_s10 | e_rfm_50x2_K4_select | d_rfm_50x2 | 40 | 2.08 [-6.42, 9.69] | CI includes 0 |
| (e)-(d) matched budget | E1_s20 | e_rfm_20x2_K4_select | d_rfm_20x2 | 40 | -0.18 [-5.54, 4.79] | CI includes 0 |
| (e)-(d) matched budget | E1_s20 | e_rfm_50x2_K4_select | d_rfm_50x2 | 40 | 1.82 [-2.75, 6.33] | CI includes 0 |
| (e)-(d) matched budget | E2_p0.3 | e_rfm_20x2_K4_select | d_rfm_20x2 | 40 | 4.26 [0.50, 7.90] | favours second |
| (e)-(d) matched budget | E2_p0.3 | e_rfm_50x2_K4_select | d_rfm_50x2 | 40 | 4.08 [-2.70, 12.12] | CI includes 0 |
| (e)-(d) matched budget | E2_p0.6 | e_rfm_20x2_K4_select | d_rfm_20x2 | 40 | 2.67 [-1.41, 7.11] | CI includes 0 |
| (e)-(d) matched budget | E2_p0.6 | e_rfm_50x2_K4_select | d_rfm_50x2 | 40 | -3.17 [-11.21, 3.66] | CI includes 0 |
| ORACLE UPPER BOUND - (d), not a method | E0 | ORACLE_UPPER_BOUND_rfm_20x2_K4 | d_rfm_20x2 | 44 | -8.99 [-12.94, -5.20] | favours first |
| ORACLE UPPER BOUND - (d), not a method | E0 | ORACLE_UPPER_BOUND_rfm_50x2_K4 | d_rfm_50x2 | 44 | -10.68 [-14.82, -6.82] | favours first |
| ORACLE UPPER BOUND - (d), not a method | E1_s0 | ORACLE_UPPER_BOUND_rfm_20x2_K4 | d_rfm_20x2 | 40 | -7.17 [-12.12, -3.20] | favours first |
| ORACLE UPPER BOUND - (d), not a method | E1_s0 | ORACLE_UPPER_BOUND_rfm_50x2_K4 | d_rfm_50x2 | 40 | -7.89 [-10.41, -5.31] | favours first |
| ORACLE UPPER BOUND - (d), not a method | E1_s5 | ORACLE_UPPER_BOUND_rfm_20x2_K4 | d_rfm_20x2 | 40 | -8.14 [-12.87, -4.34] | favours first |
| ORACLE UPPER BOUND - (d), not a method | E1_s5 | ORACLE_UPPER_BOUND_rfm_50x2_K4 | d_rfm_50x2 | 40 | -8.53 [-11.53, -5.27] | favours first |
| ORACLE UPPER BOUND - (d), not a method | E1_s10 | ORACLE_UPPER_BOUND_rfm_20x2_K4 | d_rfm_20x2 | 40 | -8.19 [-13.03, -4.29] | favours first |
| ORACLE UPPER BOUND - (d), not a method | E1_s10 | ORACLE_UPPER_BOUND_rfm_50x2_K4 | d_rfm_50x2 | 40 | -10.80 [-19.21, -3.81] | favours first |
| ORACLE UPPER BOUND - (d), not a method | E1_s20 | ORACLE_UPPER_BOUND_rfm_20x2_K4 | d_rfm_20x2 | 40 | -10.11 [-15.04, -5.89] | favours first |
| ORACLE UPPER BOUND - (d), not a method | E1_s20 | ORACLE_UPPER_BOUND_rfm_50x2_K4 | d_rfm_50x2 | 40 | -11.24 [-14.70, -7.83] | favours first |
| ORACLE UPPER BOUND - (d), not a method | E2_p0.3 | ORACLE_UPPER_BOUND_rfm_20x2_K4 | d_rfm_20x2 | 40 | -7.19 [-11.02, -4.21] | favours first |
| ORACLE UPPER BOUND - (d), not a method | E2_p0.3 | ORACLE_UPPER_BOUND_rfm_50x2_K4 | d_rfm_50x2 | 40 | -10.33 [-15.32, -5.78] | favours first |
| ORACLE UPPER BOUND - (d), not a method | E2_p0.6 | ORACLE_UPPER_BOUND_rfm_20x2_K4 | d_rfm_20x2 | 40 | -9.39 [-14.00, -5.43] | favours first |
| ORACLE UPPER BOUND - (d), not a method | E2_p0.6 | ORACLE_UPPER_BOUND_rfm_50x2_K4 | d_rfm_50x2 | 40 | -13.12 [-19.25, -7.64] | favours first |

### Other D-Flow budgets vs (b) and (c), PA-MPJPE (mm)

| comparison | setting | first | second | n | mean diff [95% CI] | reading |
|---|---|---|---|---|---|---|
| (d)-(b) other budget | E0 | d_rfm_20x2 | b_geom3_anchor0.01 | 44 | 7.20 [0.41, 15.37] | favours second |
| (d)-(b) other budget | E0 | d_rfm_50x2 | b_geom3_anchor0.01 | 44 | 11.73 [6.19, 17.81] | favours second |
| (d)-(b) other budget | E0 | d_rfm_100x20 | b_geom3_anchor0.01 | 44 | 6.83 [-1.23, 16.00] | CI includes 0 |
| (d)-(b) other budget | E1_s0 | d_rfm_20x2 | b_geom3_anchor0.01 | 40 | 11.98 [0.18, 21.52] | favours second |
| (d)-(b) other budget | E1_s0 | d_rfm_50x2 | b_geom3_anchor0.01 | 40 | 10.84 [-2.82, 21.70] | CI includes 0 |
| (d)-(b) other budget | E1_s5 | d_rfm_20x2 | b_geom3_anchor0.01 | 40 | 11.86 [-1.95, 23.86] | CI includes 0 |
| (d)-(b) other budget | E1_s5 | d_rfm_50x2 | b_geom3_anchor0.01 | 40 | 11.99 [-2.84, 24.12] | CI includes 0 |
| (d)-(b) other budget | E1_s10 | d_rfm_20x2 | b_geom3_anchor0.01 | 40 | 6.37 [-7.11, 18.68] | CI includes 0 |
| (d)-(b) other budget | E1_s10 | d_rfm_50x2 | b_geom3_anchor0.01 | 40 | 8.02 [-1.24, 17.68] | CI includes 0 |
| (d)-(b) other budget | E1_s20 | d_rfm_20x2 | b_geom3_anchor0.01 | 40 | 8.92 [-6.08, 23.04] | CI includes 0 |
| (d)-(b) other budget | E1_s20 | d_rfm_50x2 | b_geom3_anchor0.01 | 40 | 12.07 [-4.64, 28.94] | CI includes 0 |
| (d)-(b) other budget | E2_p0.3 | d_rfm_20x2 | b_geom3_anchor0.01 | 40 | 13.17 [4.48, 21.37] | favours second |
| (d)-(b) other budget | E2_p0.3 | d_rfm_50x2 | b_geom3_anchor0.01 | 40 | 20.62 [11.96, 29.65] | favours second |
| (d)-(b) other budget | E2_p0.6 | d_rfm_20x2 | b_geom3_anchor0.01 | 40 | 17.11 [5.74, 28.60] | favours second |
| (d)-(b) other budget | E2_p0.6 | d_rfm_50x2 | b_geom3_anchor0.01 | 40 | 35.20 [22.97, 50.55] | favours second |
| (d)-(c) other budget | E0 | d_rfm_20x2 | c_pose_only | 44 | 22.14 [15.43, 29.06] | favours second |
| (d)-(c) other budget | E0 | d_rfm_50x2 | c_pose_only | 44 | 26.67 [21.15, 32.07] | favours second |
| (d)-(c) other budget | E0 | d_rfm_100x20 | c_pose_only | 44 | 21.77 [13.27, 30.36] | favours second |
| (d)-(c) other budget | E1_s0 | d_rfm_20x2 | c_pose_only | 40 | 26.82 [17.44, 35.87] | favours second |
| (d)-(c) other budget | E1_s0 | d_rfm_50x2 | c_pose_only | 40 | 25.69 [17.72, 33.86] | favours second |
| (d)-(c) other budget | E1_s5 | d_rfm_20x2 | c_pose_only | 40 | 27.84 [18.13, 37.19] | favours second |
| (d)-(c) other budget | E1_s5 | d_rfm_50x2 | c_pose_only | 40 | 27.96 [19.51, 36.90] | favours second |
| (d)-(c) other budget | E1_s10 | d_rfm_20x2 | c_pose_only | 40 | 27.59 [17.38, 37.42] | favours second |
| (d)-(c) other budget | E1_s10 | d_rfm_50x2 | c_pose_only | 40 | 29.23 [20.27, 38.83] | favours second |
| (d)-(c) other budget | E1_s20 | d_rfm_20x2 | c_pose_only | 40 | 30.94 [20.79, 40.20] | favours second |
| (d)-(c) other budget | E1_s20 | d_rfm_50x2 | c_pose_only | 40 | 34.09 [23.66, 44.05] | favours second |
| (d)-(c) other budget | E2_p0.3 | d_rfm_20x2 | c_pose_only | 40 | 28.59 [16.18, 41.62] | favours second |
| (d)-(c) other budget | E2_p0.3 | d_rfm_50x2 | c_pose_only | 40 | 36.04 [24.13, 49.02] | favours second |
| (d)-(c) other budget | E2_p0.6 | d_rfm_20x2 | c_pose_only | 40 | 37.81 [28.35, 46.27] | favours second |
| (d)-(c) other budget | E2_p0.6 | d_rfm_50x2 | c_pose_only | 40 | 55.90 [42.69, 69.33] | favours second |

Per-image medians, PA-MPVPE, reprojection RMS, observed/hidden angle splits, p90 times and all other comparisons are in `p1_grid/aggregates.csv` and `p1_grid/paired_differences.csv`; raw rows in `p1_grid/rows.csv`.

### Q2 slopes (descriptive, this dev set only)

Evidence quality (E1, oracle-derived):

| arm | PA-MPJPE at sigma 0/5/10/20 px | least-squares slope mm/px | E0 minus oracle sigma 0 (mm) |
|---|---|---|---|
| a_passthrough | 54.1 / 54.1 / 54.1 / 54.1 | -0.000 | 0.67 |
| b_geom3_anchor0.01 | 67.9 / 69.0 / 74.2 / 75.0 | 0.386 | 0.54 |
| c_pose_only | 53.0 / 53.0 / 53.0 / 53.0 | -0.000 | 0.45 |
| c_one_step | 53.3 / 53.3 / 53.3 / 53.3 | -0.000 | 0.44 |
| d_rfm_20x2 | 79.8 / 80.9 / 80.6 / 84.0 | 0.199 | -4.23 |
| d_rfm_50x2 | 78.7 / 81.0 / 82.2 / 87.1 | 0.414 | 1.44 |
| d_rfm_100x4 | 84.1 / 84.4 / 82.7 / 90.1 | 0.295 | 3.27 |

Prior compute and hypotheses at E0 (positive = error rises with more compute):

| from | to | change in mean PA-MPJPE (mm) | extra median CPU s | mm per s |
|---|---|---|---|---|
| d_rfm_20x2 | d_rfm_50x2 | 4.53 | 0.43 | 10.47 |
| d_rfm_50x2 | d_rfm_100x4 | 7.21 | 1.19 | 6.05 |
| d_rfm_100x4 | d_rfm_100x20 | -12.11 | 3.89 | -3.12 |
| d_rfm_20x2 | e_rfm_20x2_K4_select | 2.93 | 0.90 | 3.25 |
| d_rfm_50x2 | e_rfm_50x2_K4_select | 3.88 | 2.20 | 1.76 |

The learned correction's output is numerically almost unchanged across sigma 0–20 px [measured]; **[hypothesis]** it relies on the CLIFF parameters far more than on the keypoints.

### Diagnostics that qualify P1 [measured]

1. **E1 is not camera-consistent.** Comparing the oracle projection with the cached detector keypoints on confident joints: median scale detector/oracle = 0.900 (p10-p90 0.877-0.913), median RMS oracle vs detector = 36.3 px, 15.9 px after removing scale and shift (n = 40). The evidence camera and the true camera differ by about 10% in scale. Passthrough therefore has a larger reprojection RMS against sigma-0 oracle keypoints (75 px) than against the detector (62 px), and neither `geometric_fit` (8 joint rotations) nor body-only D-Flow can move the camera or translation to absorb this. **[hypothesis]** this is why oracle keypoints do not help any fitting arm; this run cannot separate "the prior adds nothing" from "body-only fitting against a mis-scaled camera hurts".
2. **D-Flow fits are not reproducible per image across hardware, and vary strongly with the source seed.** Deterministic and learned arms match the cached GPU rows; D-Flow arms do not:

| arm | CPU mean | cached GPU mean | mean abs per-image diff | max abs per-image diff |
|---|---|---|---|---|
| cliff | 54.74 | 54.74 | 0.000 | 0.00 |
| geometry_3 | 68.40 | 68.40 | 0.000 | 0.01 |
| pose_only | 53.46 | 53.46 | 0.000 | 0.00 |
| pose_rfm_20x2 | 75.60 | 75.12 | 11.239 | 60.90 |
| pose_rfm_50x2 | 80.13 | 81.20 | 12.701 | 69.30 |
| pose_rfm_100x4 | 87.34 | 91.58 | 18.064 | 67.60 |
| pose_rfm_100x20 | 75.23 | 86.35 | 20.305 | 152.53 |

   On CPU the fits are bit-reproducible (checked in `test_probes.py`). Seed-to-seed spread of PA-MPJPE within an image:

| setting, budget | K | mean within-image SD mm | mean within-image range mm | per-seed means mm |
|---|---|---|---|---|
| E0|rfm_20x2 | 4 | 9.8 | 21.8 | 75.6 / 75.4 / 80.2 / 74.9 |
| E0|rfm_50x2 | 4 | 10.8 | 24.3 | 80.1 / 83.3 / 82.2 / 76.9 |
| E1_s0|rfm_20x2 | 4 | 8.1 | 18.4 | 79.8 / 81.2 / 83.2 / 82.5 |
| E1_s0|rfm_50x2 | 4 | 12.1 | 27.3 | 78.7 / 85.4 / 87.8 / 85.4 |
| E1_s10|rfm_20x2 | 4 | 8.8 | 19.6 | 80.6 / 81.6 / 84.1 / 82.3 |
| E1_s10|rfm_50x2 | 4 | 13.3 | 29.2 | 82.2 / 85.3 / 90.6 / 85.9 |
| E1_s20|rfm_20x2 | 4 | 9.0 | 19.6 | 84.0 / 82.6 / 84.8 / 84.2 |
| E1_s20|rfm_50x2 | 4 | 12.0 | 26.6 | 87.1 / 87.8 / 90.3 / 88.2 |
| E2_p0.3|rfm_20x2 | 4 | 8.2 | 18.2 | 81.6 / 80.9 / 85.4 / 86.3 |
| E2_p0.3|rfm_50x2 | 4 | 12.8 | 28.3 | 89.0 / 91.8 / 93.7 / 95.7 |
| E1_s5|rfm_20x2 | 4 | 8.3 | 18.7 | 80.9 / 81.8 / 82.9 / 82.6 |
| E1_s5|rfm_50x2 | 4 | 11.2 | 24.9 | 81.0 / 84.8 / 87.5 / 86.3 |
| E2_p0.6|rfm_20x2 | 4 | 9.1 | 20.1 | 90.8 / 90.0 / 94.1 / 90.4 |
| E2_p0.6|rfm_50x2 | 4 | 12.8 | 28.9 | 108.9 / 107.5 / 111.5 / 112.7 |

   The cached `pose_rfm_100x20` mean (86.35) and this run's (75.23) differ by 11 mm with the same code, seed and inputs. Any single-seed D-Flow number on 44 images carries roughly ±10 mm per image of seed/hardware noise.

## P2. Gain vs distance from AMASS (exploratory) [measured]

**This is not an OOD detector, and n = 44 images / 11 sequences has little power.** Twenty correlations are reported without multiplicity correction; one or two CIs excluding 0 are expected by chance.

Reference set: 873,552 poses (CMU: 2082 files, 3,509,624 frames -> 351,903, KIT: 4232 files, 3,971,045 frames -> 399,085, BMLmovi: 1801 files, 1,216,725 frames -> 122,564), every 10th raw frame of every pose file under CMU, KIT and BMLmovi. It is a **proxy**: the released PoseRFM checkpoint was trained on the authors' AMASS split, which is not known exactly. Distance: mean geodesic angle over body joints 1..21 (root excluded), exact blocked brute-force search; d1 = nearest, d5 = mean of the 5 nearest. d1_deg: min 7.6, median 12.6, p90 16.9, max 19.2 deg, d5_deg: min 7.7, median 12.8, p90 17.1, max 19.5 deg.

| distance | gain (positive = second arm better) | n | Spearman rho [95% CI] |
|---|---|---|---|
| d1_deg | cached: cliff - full_native [pa_mpjpe mm] | 44 | 0.31 [0.05, 0.57] |
| d1_deg | cached: cliff - geometry_3 [pa_mpjpe mm] | 44 | 0.19 [-0.13, 0.47] |
| d1_deg | P1 E0: (b) b_geom3_anchor0.01 - (d) d_rfm_100x20 [pa_mpjpe mm] | 44 | -0.04 [-0.32, 0.29] |
| d1_deg | P1 E0: (b) b_geom3_anchor0.01 - (d) d_rfm_100x20 [angle_all_deg deg] | 44 | -0.05 [-0.44, 0.30] |
| d1_deg | P1 E0: (c) c_pose_only - (d) d_rfm_100x20 [pa_mpjpe mm] | 44 | 0.14 [-0.28, 0.55] |
| d1_deg | P1 E0: (c) c_pose_only - (d) d_rfm_100x20 [angle_all_deg deg] | 44 | 0.01 [-0.36, 0.39] |
| d1_deg | P1 E0: (b) b_geom3_anchor0.01 - (d) d_rfm_100x4 [pa_mpjpe mm] | 44 | 0.19 [-0.19, 0.52] |
| d1_deg | P1 E0: (b) b_geom3_anchor0.01 - (d) d_rfm_100x4 [angle_all_deg deg] | 44 | 0.08 [-0.30, 0.42] |
| d1_deg | P1 E0: (c) c_pose_only - (d) d_rfm_100x4 [pa_mpjpe mm] | 44 | 0.40 [0.07, 0.69] |
| d1_deg | P1 E0: (c) c_pose_only - (d) d_rfm_100x4 [angle_all_deg deg] | 44 | 0.18 [-0.11, 0.49] |
| d5_deg | cached: cliff - full_native [pa_mpjpe mm] | 44 | 0.35 [0.10, 0.59] |
| d5_deg | cached: cliff - geometry_3 [pa_mpjpe mm] | 44 | 0.17 [-0.16, 0.46] |
| d5_deg | P1 E0: (b) b_geom3_anchor0.01 - (d) d_rfm_100x20 [pa_mpjpe mm] | 44 | -0.02 [-0.31, 0.30] |
| d5_deg | P1 E0: (b) b_geom3_anchor0.01 - (d) d_rfm_100x20 [angle_all_deg deg] | 44 | -0.02 [-0.43, 0.35] |
| d5_deg | P1 E0: (c) c_pose_only - (d) d_rfm_100x20 [pa_mpjpe mm] | 44 | 0.15 [-0.27, 0.55] |
| d5_deg | P1 E0: (c) c_pose_only - (d) d_rfm_100x20 [angle_all_deg deg] | 44 | 0.03 [-0.37, 0.42] |
| d5_deg | P1 E0: (b) b_geom3_anchor0.01 - (d) d_rfm_100x4 [pa_mpjpe mm] | 44 | 0.22 [-0.15, 0.53] |
| d5_deg | P1 E0: (b) b_geom3_anchor0.01 - (d) d_rfm_100x4 [angle_all_deg deg] | 44 | 0.10 [-0.28, 0.43] |
| d5_deg | P1 E0: (c) c_pose_only - (d) d_rfm_100x4 [pa_mpjpe mm] | 44 | 0.42 [0.10, 0.69] |
| d5_deg | P1 E0: (c) c_pose_only - (d) d_rfm_100x4 [angle_all_deg deg] | 44 | 0.20 [-0.10, 0.51] |

| gain | mean over the 5 images with d1 > p90 | mean over the rest |
|---|---|---|
| cached: cliff - full_native [pa_mpjpe mm] | 22.4 | -1.1 |
| cached: cliff - geometry_3 [pa_mpjpe mm] | -9.0 | -14.3 |
| P1 E0: (b) b_geom3_anchor0.01 - (d) d_rfm_100x20 [pa_mpjpe mm] | -7.4 | -6.8 |
| P1 E0: (b) b_geom3_anchor0.01 - (d) d_rfm_100x20 [angle_all_deg deg] | -1.1 | 0.5 |
| P1 E0: (c) c_pose_only - (d) d_rfm_100x20 [pa_mpjpe mm] | -14.0 | -22.8 |
| P1 E0: (c) c_pose_only - (d) d_rfm_100x20 [angle_all_deg deg] | -7.2 | -6.7 |
| P1 E0: (b) b_geom3_anchor0.01 - (d) d_rfm_100x4 [pa_mpjpe mm] | -3.3 | -20.9 |
| P1 E0: (b) b_geom3_anchor0.01 - (d) d_rfm_100x4 [angle_all_deg deg] | -0.8 | -1.4 |
| P1 E0: (c) c_pose_only - (d) d_rfm_100x4 [pa_mpjpe mm] | -9.9 | -37.0 |
| P1 E0: (c) c_pose_only - (d) d_rfm_100x4 [angle_all_deg deg] | -6.9 | -8.7 |

![scatter](p2_amass_distance/scatter.png)

Reading: no stable relation. The two intervals that exclude 0 point the opposite way from "the prior helps near its training data": the cached `full_native` gain over cliff and the `pose_only − 100x4` gap are, if anything, larger for poses **farther** from the proxy set. The same relation is absent for `100x20`. Treat as noise until replicated.

## P3. Evaluation-setting sensitivity [measured]

Re-scores the E0 predictions from P1 (plus `geometry_1/2`, recomputed) with one change at a time from the headline (Procrustes with scale, SMPL 22 joints, gendered cached target, mean of per-image means, all 44 images). `full_native` is not included (see cuts).

| setting | cliff | geometry_3 | pose_only | one_step | pose_rfm_20x2 | pose_rfm_50x2 | pose_rfm_100x4 | pose_rfm_100x20 | geometry_1 | geometry_2 |
|---|---|---|---|---|---|---|---|---|---|---|
| headline_pa_scale_j22_gendered | 54.7 | 68.4 | 53.5 | 53.8 | 75.6 | 80.1 | 87.3 | 75.2 | 81.2 | 73.7 |
| align_none_camera | 872.3 | 889.6 | 876.4 | 877.2 | 884.0 | 887.7 | 883.5 | 877.1 | 896.0 | 893.2 |
| align_pelvis | 92.4 | 108.5 | 82.5 | 82.3 | 109.5 | 121.4 | 125.2 | 111.8 | 120.4 | 112.1 |
| align_pa_noscale | 59.1 | 71.0 | 56.9 | 57.1 | 79.7 | 82.8 | 89.6 | 77.7 | 83.9 | 76.1 |
| joints_smpl24 | 61.9 | 75.0 | 60.5 | 60.8 | 84.5 | 85.6 | 93.6 | 85.2 | 88.7 | 80.4 |
| joints_detector12 | 63.6 | 79.0 | 62.7 | 63.1 | 90.1 | 91.8 | 98.8 | 88.7 | 95.5 | 85.1 |
| gt_neutral_smpl | 56.7 | 70.6 | 55.2 | 55.4 | 78.3 | 82.9 | 90.4 | 77.7 | 83.7 | 75.8 |
| reduction_pooled_over_joints_mean | 54.7 | 68.4 | 53.5 | 53.8 | 75.6 | 80.1 | 87.3 | 75.2 | 81.2 | 73.7 |
| reduction_median_of_image_means | 41.5 | 60.6 | 46.4 | 46.9 | 65.4 | 66.7 | 77.6 | 65.4 | 71.4 | 64.6 |
| reduction_pooled_over_joints_median | 39.4 | 51.2 | 36.4 | 36.7 | 54.2 | 60.9 | 63.7 | 55.6 | 59.6 | 53.9 |

Spread (max − min of the arm's metric, mm) per axis:

| arm | alignment | joint set | GT body model | reduction | leave-one-sequence-out | all except alignment none/pelvis |
|---|---|---|---|---|---|---|
| cliff | 817.6 | 8.8 | 2.0 | 15.3 | 6.9 | 24.1 |
| geometry_3 | 821.2 | 10.6 | 2.2 | 17.2 | 7.1 | 27.8 |
| pose_only | 823.0 | 9.3 | 1.8 | 17.1 | 7.1 | 26.4 |
| one_step | 823.4 | 9.3 | 1.6 | 17.0 | 7.1 | 26.4 |
| pose_rfm_20x2 | 808.4 | 14.5 | 2.7 | 21.4 | 6.1 | 35.9 |
| pose_rfm_50x2 | 807.6 | 11.6 | 2.8 | 19.2 | 7.2 | 30.8 |
| pose_rfm_100x4 | 796.2 | 11.5 | 3.0 | 23.7 | 6.1 | 35.1 |
| pose_rfm_100x20 | 801.9 | 13.5 | 2.5 | 19.7 | 6.3 | 33.1 |
| geometry_1 | 814.9 | 14.4 | 2.5 | 21.5 | 6.3 | 35.9 |
| geometry_2 | 819.6 | 11.4 | 2.1 | 19.8 | 6.3 | 31.2 |

Pairs. MDD = half-width of the 95% sequence-bootstrap CI of the paired headline difference:

| arm A | arm B | headline gap A-B mm [95% CI] | MDD mm | gap < MDD | gap < smaller arm spread | ranking flips under |
|---|---|---|---|---|---|---|
| cliff | geometry_3 | -13.66 [-20.36, -8.11] | 6.12 | False | True | none |
| cliff | pose_only | 1.28 [-0.82, 3.16] | 1.99 | True | True | align_none_camera, reduction_median_of_image_means |
| cliff | one_step | 0.97 [-1.15, 2.90] | 2.03 | True | True | align_none_camera, reduction_median_of_image_means |
| cliff | pose_rfm_20x2 | -20.86 [-27.86, -13.91] | 6.98 | False | True | none |
| cliff | pose_rfm_50x2 | -25.39 [-32.06, -18.80] | 6.63 | False | False | none |
| cliff | pose_rfm_100x4 | -32.60 [-43.37, -22.52] | 10.43 | False | False | none |
| cliff | pose_rfm_100x20 | -20.49 [-29.36, -11.65] | 8.86 | False | True | none |
| cliff | geometry_1 | -26.42 [-35.86, -18.52] | 8.67 | False | False | none |
| cliff | geometry_2 | -18.93 [-26.65, -11.93] | 7.36 | False | True | none |
| geometry_3 | pose_only | 14.94 [9.97, 21.09] | 5.56 | False | True | none |
| geometry_3 | one_step | 14.63 [9.74, 20.66] | 5.46 | False | True | none |
| geometry_3 | pose_rfm_20x2 | -7.20 [-15.37, -0.41] | 7.48 | True | True | align_none_camera |
| geometry_3 | pose_rfm_50x2 | -11.73 [-17.81, -6.19] | 5.81 | False | True | align_none_camera |
| geometry_3 | pose_rfm_100x4 | -18.94 [-28.50, -10.54] | 8.98 | False | True | align_none_camera |
| geometry_3 | pose_rfm_100x20 | -6.83 [-16.00, 1.23] | 8.62 | True | True | align_none_camera |
| geometry_3 | geometry_1 | -12.76 [-17.10, -8.60] | 4.25 | False | True | none |
| geometry_3 | geometry_2 | -5.27 [-8.95, -2.26] | 3.35 | False | True | none |
| pose_only | one_step | -0.31 [-0.63, -0.03] | 0.30 | False | True | align_pelvis |
| pose_only | pose_rfm_20x2 | -22.14 [-29.06, -15.43] | 6.81 | False | True | none |
| pose_only | pose_rfm_50x2 | -26.67 [-32.07, -21.15] | 5.46 | False | False | none |
| pose_only | pose_rfm_100x4 | -33.88 [-44.46, -24.25] | 10.11 | False | False | none |
| pose_only | pose_rfm_100x20 | -21.77 [-30.36, -13.27] | 8.54 | False | True | none |
| pose_only | geometry_1 | -27.70 [-36.92, -19.75] | 8.59 | False | False | none |
| pose_only | geometry_2 | -20.21 [-27.08, -13.83] | 6.63 | False | True | none |
| one_step | pose_rfm_20x2 | -21.83 [-28.74, -14.96] | 6.89 | False | True | none |
| one_step | pose_rfm_50x2 | -26.36 [-31.78, -20.79] | 5.49 | False | False | none |
| one_step | pose_rfm_100x4 | -33.57 [-44.12, -23.88] | 10.12 | False | False | none |
| one_step | pose_rfm_100x20 | -21.46 [-29.99, -13.13] | 8.43 | False | True | align_none_camera |
| one_step | geometry_1 | -27.39 [-36.46, -19.53] | 8.47 | False | False | none |
| one_step | geometry_2 | -19.90 [-26.68, -13.56] | 6.56 | False | True | none |
| pose_rfm_20x2 | pose_rfm_50x2 | -4.53 [-8.53, -0.14] | 4.20 | False | True | none |
| pose_rfm_20x2 | pose_rfm_100x4 | -11.74 [-17.28, -6.66] | 5.31 | False | True | align_none_camera |
| pose_rfm_20x2 | pose_rfm_100x20 | 0.37 [-5.20, 5.33] | 5.27 | True | True | align_pelvis, joints_smpl24, reduction_pooled_over_joints_median, drop courtyard_hug_00, drop courtyard_jumpBench_01, drop outdoors_crosscountry_00, drop outdoors_golf_00, drop outdoors_parcours_00 |
| pose_rfm_20x2 | geometry_1 | -5.56 [-14.80, 5.10] | 9.95 | True | True | none |
| pose_rfm_20x2 | geometry_2 | 1.93 [-5.81, 11.14] | 8.48 | True | True | align_none_camera, align_pelvis, drop outdoors_parcours_00 |
| pose_rfm_50x2 | pose_rfm_100x4 | -7.21 [-14.70, -0.05] | 7.33 | True | True | align_none_camera |
| pose_rfm_50x2 | pose_rfm_100x20 | 4.90 [-1.94, 11.42] | 6.68 | True | True | none |
| pose_rfm_50x2 | geometry_1 | -1.02 [-9.66, 8.08] | 8.87 | True | True | align_pelvis, reduction_pooled_over_joints_median, drop courtyard_basketball_01, drop downtown_walkDownhill_00, drop outdoors_crosscountry_00, drop outdoors_freestyle_01 |
| pose_rfm_50x2 | geometry_2 | 6.46 [-0.18, 13.66] | 6.92 | True | True | align_none_camera |
| pose_rfm_100x4 | pose_rfm_100x20 | 12.11 [4.75, 19.22] | 7.24 | False | True | none |
| pose_rfm_100x4 | geometry_1 | 6.18 [-2.72, 16.67] | 9.70 | True | True | align_none_camera |
| pose_rfm_100x4 | geometry_2 | 13.67 [4.51, 24.03] | 9.76 | False | True | align_none_camera |
| pose_rfm_100x20 | geometry_1 | -5.93 [-16.33, 6.10] | 11.21 | True | True | none |
| pose_rfm_100x20 | geometry_2 | 1.56 [-6.94, 11.79] | 9.36 | True | True | align_none_camera, align_pelvis, drop outdoors_parcours_00, drop outdoors_parcours_01 |
| geometry_1 | geometry_2 | 7.49 [2.78, 12.18] | 4.70 | False | True | none |

Reading:

- Changing the setting moves every arm's level by far more than the gaps between close arms (reduction alone: 15–24 mm; joint set: 9–15 mm; neutral vs gendered target: 1.6–3.0 mm; leave-one-sequence-out: 6–7 mm). By the literal pre-registered rule (gap smaller than the arm's spread), almost every gap is "not resolvable"; the level spread is mostly common to all arms, so the sign-stability and MDD columns are the more useful test.
- **Not resolvable by this benchmark:** cliff vs pose_only (1.28 mm, MDD 1.99, flips under median reduction and camera-space alignment), cliff vs one_step (0.97, MDD 2.03, same flips), pose_only vs one_step (0.31, flips under pelvis alignment), most D-Flow budgets against each other (100x4 is the only consistently worst one) and most D-Flow vs geometry_1/2 pairs.
- **Resolvable (CI excludes 0, no flip outside camera-space alignment):** cliff / pose_only / one_step are better than every geometry and every body-only D-Flow arm by 13–34 mm; geometry_3 is better than geometry_1/2.
- [cached] `full_native` − cliff = −1.55 mm [−8.97, 6.07] and `full_native` − pose_only = −0.27 mm [−6.96, 6.47] (sequence bootstrap on the cached GPU rows): the cached headline ordering full_native < pose_only < one_step < cliff spans 1.55 mm against an MDD of about 7 mm, so it is not resolvable either.
- Camera-space error ("none") is about 0.8–0.9 m for every arm and reflects translation, not pose; it is listed for completeness only.

Cached targets store joints, vertices and rotations but not betas or gender. Both were recovered exactly (SMPL vertices are affine in betas and translation once rotations are fixed): max vertex residual 0.0020 mm, genders {'male': 22, 'female': 22}. Neutral targets and SMPL-24 joints are regenerated from these.

## Deviations, cuts and failures

1. **`full_native` not regenerated (cut by rule).** One native 100x20 fit took 5.9 s, so 100 steps × 400 updates projects to about 118 s per image, 86 min for 44 images, above 25% of the remaining deadline (77 min) at decision time. P3 therefore lacks it, and Q1 is tested only for body-only D-Flow.
2. **`outdoors_crosscountry_00` (4 images) excluded from E1/E2.** Its cached targets have joints with negative camera-space depth, so they cannot be projected. E1/E2 use 40 images in 10 sequences; E0 uses all 44. Paired differences at E1/E2 are over those 40.
3. **Populated AMASS `split_manifest.json` not available.** `01_fastrfm/resources/data/amass/split_manifest.json` is absent from the packs; the copy tracked in git (`data/amass/split_manifest.json`, sha256 `0dcea57b…`) has an empty train list and does not match the hash in `DEVIN_CLOUD_ASSETS_20261128.json` (`58c8a4b6…`). P2 uses the rule of `generate_dataset_manifest` instead: every `*.npz` with a `poses` array under the three train datasets. Raw frames are subsampled without the trim/resample of `process_amass_npz`.
4. **Budget naming.** The task text says "steps x updates"; the frozen driver labels arms `pose_rfm_{updates}x{steps}` and those cached arms were reproduced (NFE 44, 104, 408, 2040 match the cached rows).
5. **Primary (d) at E0 is `100x4`**, as pre-registered, not `100x20`. With `100x20` at E0: (d)−(b) = +6.8 mm [−1.2, 16.0], (d)−(c) = +21.8 mm [13.3, 30.4]; the reading is the same.
6. **No grid cuts:** 100x20 (E0 only, as specified "if the deadline allows"), E2 p = 0.6, E1 sigma 5 and K = 4 were all run. 100x20 was not run on E1/E2, and (e) was run at 20x2 and 50x2 only.
7. **D-Flow per-image values do not match the cached GPU rows** (not part of the P0 gate; see diagnostics).
8. Raw `*.jsonl` rows are gitignored by the repository whitelist; the same rows are committed as CSV (`p1_grid/rows.csv`, `p0_reproduction/per_image.csv`). The tarball contains both. Fitted parameters (`.pt`) were kept outside the repository and are not shipped.
9. `geometric_fit` with a different anchor needed a copy of the function (`common.geometric_fit_anchor`); at anchor 0.01 it is asserted byte-identical to the runtime original on all 44 images.

## What this does and does not show

Shows [measured], on 44 dev images:

- The frozen benchmark is reproducible on CPU for the deterministic and learned arms.
- Body-only PoseRFM D-Flow at 20x2–100x20, single seed or K = 4 with reprojection selection, is worse than passthrough and the learned correction by 20–35 mm PA-MPJPE at E0 (more on E1/E2) and 5–12 deg, at roughly 300–6000× their CPU time, on real and on oracle-derived keypoints.
- Lower reprojection error did not mean lower 3D error for any fitting arm.
- The benchmark cannot rank arms closer than about 2 mm (regressor-like arms) or 5–10 mm (any D-Flow arm).

Does not show:

- Anything about `full_native` (camera and root optimised, 400 updates), the only cached D-Flow arm on par with the regressor. Q1 for the full method is untested here.
- That a pose prior is useless when evidence is weak: E1/E2 are mis-scaled relative to the evidence camera, and body-only fitting cannot compensate. The dropout result may be an artefact of that.
- Anything about held-out data, other priors, other detectors, GPU latency, or training-distribution effects (P2 is a proxy with little power).
- Seed-averaged D-Flow performance: only 4 seeds at two budgets.

## Reproduction

Scripts depend on **runtime code that lives in the Drive code pack (`fastrfm_code.tar.gz`: `01_fastrfm/resources/runtime/…`) and on the PoseDFlow checkout; that runtime is not yet on GitHub.** They do not run from a plain clone.

```bash
cd ~/HPE            # checkout with the code pack overlaid, PoseDFlow at 01_fastrfm/PoseDFlow
D=$PWD/01_fastrfm/resources/results/q1q2_probes_20261128_cloud
export OMP_NUM_THREADS=2
./hpe python $D/p0_reproduce.py
./hpe python $D/test_probes.py              # RNG separation + leakage guard (software checks)
./hpe python $D/p1_grid.py                  # all settings, K=4, 100x20@E0; resumable
./hpe python $D/p1_aggregate.py
./hpe python $D/p1_diagnostics.py
./hpe python $D/p2_amass_distance.py --distances   # AMASS unpacked to ~/scratch/amass
./hpe python $D/p2_amass_distance.py
./hpe python $D/p3_eval_sensitivity.py
./hpe python $D/make_report.py              # README tables, pip_freeze.txt, manifest.json
```

- Code: FastRFM base commit `8179dce102770b504369a90efed9ce062b1bf254` (branch `cursor/fit-trained-source-correction`), runs made on `devin/q1q2-probes-20261128` at pre-registration commit `57bb608`. Working tree dirty by design: the Drive code pack was overlaid on the checkout (tracked files modified: .gitignore, 01_fastrfm/resources/results/q1q2_probes_20261128_cloud/make_report.py, README.md, pyproject.toml; plus untracked runtime files). None of that is committed. PoseDFlow commit `bf9b78b8816257fdd63f7396c3ee89e593d015d5`.
- Hardware and threads: Intel(R) Xeon(R) Processor, 2 vCPU, 7.8 GiB RAM, no GPU; Python 3.12.16, torch 2.15.0+cpu; `torch.set_num_threads(2)`, `OMP_NUM_THREADS=2`; peak RSS: P0 0.66 GiB, P2 1.18 GiB, P3 0.81 GiB, P1 0.66 GiB (limit 6 GiB).
- RNG: observation noise and dropout come from `numpy.random.default_rng` seeded with `sha256("obs|<image id>|<setting>")`; noise and dropout draws are always made for all 21 rows so one does not shift the other. D-Flow sources use `torch.manual_seed(k)` inside a forked RNG scope in `PoseDFlow.fit`, k = 0..3. `test_probes.py` asserts that changing either leaves the other byte-identical, that E0 inputs and outputs of (b), (c), (d) are byte-identical when target fields are perturbed, and that E1/E2 read target joints only at mask = True rows. Bootstrap: 10,000 resamples of sequences, seed 20261128, percentile 95% intervals.
- Packs: `fastrfm_core.tar` `4c304798…`, `fastrfm_code.tar.gz` `8b0ca097…`, `fastrfm_data_amass_ehf.tar` `9280ef05…` (verified against `SHA256SUMS`); AMASS tarballs CMU `c360b829…`, KIT `2f259ea4…`, BMLmovi verified against `DEVIN_CLOUD_ASSETS_20261128.json`.

| asset | sha256 |
|---|---|
| validation.pt | `a9a771b3616190ad8ae070ac5473f0512011590c06034e181b3e188c03ac89f2` |
| train.pt | `dea36bb52e10e03c6d686441c20ed11c1d00bc703f89b5f387bd88292785e5c9` |
| seed0/pose_only.pt | `80c96d90fce25b49a347fa3a430eeae42f27407215053fd98e744accf1364f10` |
| seed0/one_step.pt | `afb74af0dc7e6774f6398c7d7bdab684ba4a4e1990800601a3cf959a62554f99` |
| cached per_image.jsonl | `f8a2c38debfd5ef1d021f4ddce6e62cd18c7d613c11f8db9c462a72d46916d1b` |
| frozen benchmark_original.py | `0679ccde036290b458ca2c5eb9a78f1871c27caa21a738d00b9928b85ff13fa6` |
| PoseRFM checkpoint | `684f5515b6a0e9435fdbeedb62a7f1b006a23b3d2b59e3a45cd644646ae6e176` |
| runtime fastrfm_one_step.py | `a1ee6e25eaebafc6ff1c5e4b653b005f97c70623e3fecbc0fb312b81d07bf3ad` |
| runtime fastrfm_posedflow.py | `28bfa77979fc04b0f715f8a15edfac2e5216a46906ca3390cbb2ee0687b430f3` |
| SMPL basicmodel_f_lbs_10_207_0_v1.1.0.pkl | `6d4a1791b6b94880397e1a3a4539b703a228d2150c57de7b288389a8115f4ef0` |
| SMPL basicmodel_m_lbs_10_207_0_v1.1.0.pkl | `ed4d55bb3041fefc6f73b70694d6c8edc1020c0d07340be5cc651cae2c6a6ae3` |
| SMPL basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl | `4924f235e63f7c5d5b690acedf736419c2edb846a2d69fc0956169615fa75688` |

Full hashes of every script and output are in `manifest.json`; the environment is in `pip_freeze.txt`.

## Files

- `p0_reproduction/` — `summary.json`, `per_image.csv`
- `p1_grid/` — `rows.csv` (one row per arm × setting × image), `aggregates.csv`, `paired_differences.csv`, `summary.json` (pre-registered checks, slopes), `diagnostics.json`, `software_checks.json`, plots
- `p2_amass_distance/` — `distances.csv`, `gains.csv`, `correlations.json`, `reference_set.json`, `scatter.png`
- `p3_eval_sensitivity/` — `per_image.csv`, `settings_table.csv`, `pairs.csv`, `summary.json`
