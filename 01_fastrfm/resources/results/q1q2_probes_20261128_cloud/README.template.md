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

{{P0}}

`low_confidence_mpjpe` is undefined (no masked or low-confidence detector-mapped joint) for all 44 images at E0, in both the cached rows and this run. Cached latencies were not reproduced; the CPU times above start from cached evidence and exclude detection and CLIFF, so they are not comparable with the cached L4 RGB-to-mesh latencies (0.098–24 s).

## P1. Prior choice × keypoint error model [measured]

Arms: (a) passthrough; (b) `geometric_fit`, 3 updates, anchor 0.01 / 0.1 / 1.0; (c) `pose_only` and `one_step` checkpoints; (d) body-only PoseRFM D-Flow, seed 0, budgets 20x2, 50x2, 100x4 (and 100x20 at E0 only); (e) K = 4 source seeds at 20x2 and 50x2, selected by the adapter's own reprojection objective. `ORACLE_UPPER_BOUND_*` picks the best of the 4 by PA-MPJPE using ground truth; it is **not a method**.

Settings: E0 = real cached detector keypoints (44 images, 11 sequences). E1 = **oracle-derived synthetic evidence**, target joints projected with the evidence camera plus Gaussian noise sigma 0/5/10/20 px, cached mask kept, confidence 1. E2 = E1 at sigma 10 plus limb dropout p = 0.3/0.6. E1/E2 use 40 images, 10 sequences (see deviations). E1 measures sensitivity to evidence quality and is not a realistic detector.

### E0, all arms

{{E0}}

![quality vs CPU time](p1_grid/quality_vs_cpu_time_E0.png)

Times are inclusive per image from cached evidence: preparation (evidence copy / synthetic keypoints, < 1 ms), fitting, and decoding + FK + mesh (one SMPL forward). (e) rows and the oracle row carry the summed time of all K fits plus selection. P1 ran alone on the machine.

### Mean PA-MPJPE (mm) by setting

{{GRID_PA}}

### Mean joint-angle error (deg, joints 1..21) by setting

{{GRID_ANGLE}}

### Mean joint-angle error on hidden/dropped joints (deg)

{{GRID_HIDDEN}}

### Mean pelvis-relative MPJPE (mm)

{{GRID_MPJPE}}

### Mean low-confidence MPJPE (mm; defined only where a mapped joint is masked, i.e. E2)

{{GRID_LOW}}

![arms by setting](p1_grid/arms_by_setting.png)

### Paired differences, PA-MPJPE (mm), 95% sequence-bootstrap CI

{{PAIR_PA}}

### Paired differences, joint-angle error (deg)

{{PAIR_ANGLE}}

![paired differences](p1_grid/paired_differences.png)

### (e) K = 4 with reprojection selection vs (d) single seed, PA-MPJPE (mm)

{{PAIR_E}}

### Other D-Flow budgets vs (b) and (c), PA-MPJPE (mm)

{{PAIR_OTHER}}

Per-image medians, PA-MPVPE, reprojection RMS, observed/hidden angle splits, p90 times and all other comparisons are in `p1_grid/aggregates.csv` and `p1_grid/paired_differences.csv`; raw rows in `p1_grid/rows.csv`.

### Q2 slopes (descriptive, this dev set only)

Evidence quality (E1, oracle-derived):

{{SLOPE_EVIDENCE}}

Prior compute and hypotheses at E0 (positive = error rises with more compute):

{{SLOPE_COMPUTE}}

The learned correction's output is numerically almost unchanged across sigma 0–20 px [measured]; **[hypothesis]** it relies on the CLIFF parameters far more than on the keypoints.

### Diagnostics that qualify P1 [measured]

1. **E1 is not camera-consistent.** Comparing the oracle projection with the cached detector keypoints on confident joints: {{CAM}}. The evidence camera and the true camera differ by about 10% in scale. Passthrough therefore has a larger reprojection RMS against sigma-0 oracle keypoints (75 px) than against the detector (62 px), and neither `geometric_fit` (8 joint rotations) nor body-only D-Flow can move the camera or translation to absorb this. **[hypothesis]** this is why oracle keypoints do not help any fitting arm; this run cannot separate "the prior adds nothing" from "body-only fitting against a mis-scaled camera hurts".
2. **D-Flow fits are not reproducible per image across hardware, and vary strongly with the source seed.** Deterministic and learned arms match the cached GPU rows; D-Flow arms do not:

{{CPU_VS_GPU}}

   On CPU the fits are bit-reproducible (checked in `test_probes.py`). Seed-to-seed spread of PA-MPJPE within an image:

{{SEEDS}}

   The cached `pose_rfm_100x20` mean (86.35) and this run's (75.23) differ by 11 mm with the same code, seed and inputs. Any single-seed D-Flow number on 44 images carries roughly ±10 mm per image of seed/hardware noise.

## P2. Gain vs distance from AMASS (exploratory) [measured]

**This is not an OOD detector, and n = 44 images / 11 sequences has little power.** Twenty correlations are reported without multiplicity correction; one or two CIs excluding 0 are expected by chance.

Reference set: {{REF_COUNT}}, every 10th raw frame of every pose file under CMU, KIT and BMLmovi. It is a **proxy**: the released PoseRFM checkpoint was trained on the authors' AMASS split, which is not known exactly. Distance: mean geodesic angle over body joints 1..21 (root excluded), exact blocked brute-force search; d1 = nearest, d5 = mean of the 5 nearest. {{P2_DIST}}.

{{P2}}

{{P2_FAR}}

![scatter](p2_amass_distance/scatter.png)

Reading: no stable relation. The two intervals that exclude 0 point the opposite way from "the prior helps near its training data": the cached `full_native` gain over cliff and the `pose_only − 100x4` gap are, if anything, larger for poses **farther** from the proxy set. The same relation is absent for `100x20`. Treat as noise until replicated.

## P3. Evaluation-setting sensitivity [measured]

Re-scores the E0 predictions from P1 (plus `geometry_1/2`, recomputed) with one change at a time from the headline (Procrustes with scale, SMPL 22 joints, gendered cached target, mean of per-image means, all 44 images). `full_native` is not included (see cuts).

{{P3_SETTINGS}}

Spread (max − min of the arm's metric, mm) per axis:

{{P3_SPREAD}}

Pairs. MDD = half-width of the 95% sequence-bootstrap CI of the paired headline difference:

{{P3_PAIRS}}

Reading:

- Changing the setting moves every arm's level by far more than the gaps between close arms (reduction alone: 15–24 mm; joint set: 9–15 mm; neutral vs gendered target: 1.6–3.0 mm; leave-one-sequence-out: 6–7 mm). By the literal pre-registered rule (gap smaller than the arm's spread), almost every gap is "not resolvable"; the level spread is mostly common to all arms, so the sign-stability and MDD columns are the more useful test.
- **Not resolvable by this benchmark:** cliff vs pose_only (1.28 mm, MDD 1.99, flips under median reduction and camera-space alignment), cliff vs one_step (0.97, MDD 2.03, same flips), pose_only vs one_step (0.31, flips under pelvis alignment), most D-Flow budgets against each other (100x4 is the only consistently worst one) and most D-Flow vs geometry_1/2 pairs.
- **Resolvable (CI excludes 0, no flip outside camera-space alignment):** cliff / pose_only / one_step are better than every geometry and every body-only D-Flow arm by 13–34 mm; geometry_3 is better than geometry_1/2.
- [cached] `full_native` − cliff = −1.55 mm [−8.97, 6.07] and `full_native` − pose_only = −0.27 mm [−6.96, 6.47] (sequence bootstrap on the cached GPU rows): the cached headline ordering full_native < pose_only < one_step < cliff spans 1.55 mm against an MDD of about 7 mm, so it is not resolvable either.
- Camera-space error ("none") is about 0.8–0.9 m for every arm and reflects translation, not pose; it is listed for completeness only.

Cached targets store joints, vertices and rotations but not betas or gender. Both were recovered exactly (SMPL vertices are affine in betas and translation once rotations are fixed): {{RECOVERY}}. Neutral targets and SMPL-24 joints are regenerated from these.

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

- Code: {{GIT}}
- Hardware and threads: {{ENV}}.
- RNG: observation noise and dropout come from `numpy.random.default_rng` seeded with `sha256("obs|<image id>|<setting>")`; noise and dropout draws are always made for all 21 rows so one does not shift the other. D-Flow sources use `torch.manual_seed(k)` inside a forked RNG scope in `PoseDFlow.fit`, k = 0..3. `test_probes.py` asserts that changing either leaves the other byte-identical, that E0 inputs and outputs of (b), (c), (d) are byte-identical when target fields are perturbed, and that E1/E2 read target joints only at mask = True rows. Bootstrap: 10,000 resamples of sequences, seed 20261128, percentile 95% intervals.
- Packs: `fastrfm_core.tar` `4c304798…`, `fastrfm_code.tar.gz` `8b0ca097…`, `fastrfm_data_amass_ehf.tar` `9280ef05…` (verified against `SHA256SUMS`); AMASS tarballs CMU `c360b829…`, KIT `2f259ea4…`, BMLmovi verified against `DEVIN_CLOUD_ASSETS_20261128.json`.

{{ASSETS}}

Full hashes of every script and output are in `manifest.json`; the environment is in `pip_freeze.txt`.

## Files

- `p0_reproduction/` — `summary.json`, `per_image.csv`
- `p1_grid/` — `rows.csv` (one row per arm × setting × image), `aggregates.csv`, `paired_differences.csv`, `summary.json` (pre-registered checks, slopes), `diagnostics.json`, `software_checks.json`, plots
- `p2_amass_distance/` — `distances.csv`, `gains.csv`, `correlations.json`, `reference_set.json`, `scatter.png`
- `p3_eval_sensitivity/` — `per_image.csv`, `settings_table.csv`, `pairs.csv`, `summary.json`
