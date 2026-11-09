---
type: experiment_plan
direction: 1
updated: 2026-11-09
status: proposed_not_executed
version: quality_preservation_v2
---

# FastRFM quality-preservation plan

## Start here — corrected execution order

Current local data counts, dataset representation and exact resume behavior: [training and resume contract](TRAINING_AND_RESUME.md). Local raw frame volume exceeds the target, but the declared AMASS training split currently contains zero recordings.

**Train the initializer on a substantially bigger, diverse dataset. The earlier eight tuples from four S1 poses are a software smoke test only and must not be used to judge the research idea.** More hypotheses, cameras, training seeds or epochs do not increase the number of independent target poses or subjects.

The [implementation audit](QUALITY_IMPLEMENTATION_AUDIT_20261108.md) found hidden-coordinate leakage, mismatched source/endpoint states, observation/hypothesis seed confounding, an incorrect zero-update baseline and incompatible metric reductions. Keep the original November runs as affected historical evidence. Regenerate teacher tuples and retrain; applying a new input mask to old checkpoints does not repair their training history.

| Order | Required work | Exit evidence |
|---|---|---|
| R0. Correctness | Run the [focused regression suite](../_shared/runtime/tests/test_quality_preservation_contracts.py). Review data/metric/source hashes. | Mask invariance; same observations across hypotheses; final-source replay; correct zero-update endpoint; explicit RMS reductions. CPU checks are not a full released-prior GPU replay. |
| R1. Fresh tuple smoke | Generate a bounded new batch, inspect per-example fit and known synthetic 3D errors, then replay saved sources through the pinned prior. | Version-2 tuple manifest, original-source/frame lineage, accepted/rejected records and source–endpoint consistency. Numeric validity alone is not teacher recovery quality. |
| R2. Scale feasibility | Prepare an approved grouped training selection and cost a ~1,000-unique-pose pilot. Measure teacher batch memory/time before committing to the full dataset. | Data availability, measured label cost, independent validation/check groups, explicit runtime deadline and GPU-hour ceiling. |
| R3. Larger-data training | Target **at least 10,000 unique training poses, 10 subjects and 50 original recordings**, preferably spanning **at least 3 AMASS component datasets** and multiple action categories. | Count unique original poses, recordings, subjects and component datasets separately. These are coverage floors, not a power calculation or guarantee of quality. |
| R4. Learning curves | Compare ~1k/5k/10k unique-pose allocations under fixed grouping and matched controls; consider 50k only if development curves and cost justify it. | Validation-selected checkpoints, multiple training seeds, loss/geometry/observation ablations and a matched 2D fitting frontier. |
| R5. Image transfer | Test a frozen detector/initializer with real detected evidence. | Correct joint/camera conventions, full costs, geometry and observation-fit metrics. Synthetic-only gains remain synthetic-only. |
| R6. Confirm | Freeze the winning recipe and practical margins; evaluate eligible untouched confirmation groups once. | Paired quality/latency evidence with failures and uncertainty. No old exposed split is renamed as confirmation. |

Research-mode code rejects fewer than 10k unique training poses / 10 subjects / 50 recordings and requires separate validation/check tuples. Small data remain allowed only with explicit `--run-mode smoke`. Aim for at least 1,000 unique poses in each validation and synthetic check allocation, with subject/recording independence; finalize those counts using available groups and development variability. Do not manufacture sample size with adjacent frames. Prefer temporal spacing, varied motion phases and capped contribution per recording. Group all cropped, converted or retargeted versions of an original performance together before allocating splits.

The 1k/5k learning-curve subsets use `--run-mode smoke` and are labeled exploratory size ablations. They never satisfy the larger-data research requirement by themselves; only the qualifying full allocation uses `--run-mode research`.

If the declared AMASS training sources are absent locally, stop at data preparation and record the missing inputs. **Do not silently substitute HumanEva S1 and call it larger-data training.** Acquire additional permitted training sources only within a separately authorized data/compute launch. No dataset acquisition or remote training is performed by writing or fixing this plan.

At 10k original poses, two teacher hypotheses already produce at least 20k tuples for one observation per pose. Extra cameras/noise/masks multiply label cost. Use measured chunk/shard cost and a checkpoint/retrieval deadline; do not estimate cost from tuple count alone or launch the entire matrix without a forecast.

## Mandatory contracts — check before any research run

1. **Observed evidence only:** absent pixel coordinates are the center sentinel (500 px here), hence zero after normalization. Never export clean hidden coordinates as network inputs. Confidence is explicit. Perturbing hidden/evaluator-only values must not change inputs or outputs.
2. **Independent RNGs:** freeze camera/noise/mask by observation ID; vary only the hypothesis/source seed for alternative teacher solutions. Training RNG is separate. Hypothesis 0 and 1 must have byte-identical camera/keypoint/confidence arrays.
3. **Consistent final state:** after exactly U optimizer updates, run the flow on the final source; export that source and endpoint together. U=0 still generates an endpoint. Count final scoring and replay calls in timing/NFE. Record fixed-budget termination rather than claiming convergence.
4. **Comparable metrics:** use `pooled_reprojection_rms_px` for teacher/control/student comparisons and retain per-example squared sums, weight sums and RMS. Label mean-per-example RMS separately. Rotation and mesh errors are separate endpoints; agreement with a teacher is not ground-truth accuracy.
5. **Pinned provenance:** inspect a `--provenance-only` candidate before execution, pin its `hashes` in the expected specification, and supply `--expected-provenance`. Runs must match the prior, configuration, inputs, scripts and original-source checkout. A checksum verifies bytes, not method validity.
6. **Safe consumption:** train only from `quality_teacher_v2` accepted records whose file/input digests, source rotations, endpoint rotations, replay flags and observation pairs pass validation. Legacy audited tuples are rejected. Rejected samples remain recorded but do not enter the feature archive.
7. **Independent selection:** use training-only validation for checkpoint/model selection in research mode. Final check/confirmation never selects weights. The deterministic source baseline uses declared hypothesis 0 instead of averaging incompatible sources; the seed-conditioned network uses both hypotheses. Report effective example and optimization budgets so added teacher targets are visible.
8. **Fair timing:** the current initializer runner explicitly labels refinement-only timings; these are not full-system acceleration results. Before a speed claim, measure detector, learned or conventional initialization, transport, refinement, conversion, replay/routing overhead and failures on the same hardware. Reusing saved initial sources is valid for a quality control, not a measured initialization-speed control.

The current teacher preparation accepts an explicit `--selection-manifest` containing `inputs` with `split`, `path` and `frame`; it checks frame uniqueness/range and subject separation. The default hard-coded HumanEva selection remains a smoke fixture. Teacher generation is chunked with `--batch-size`; multiple frames in one recording receive distinct tuple names. Varying masks/noise/camera conditions beyond the present fixed-leg/two-pixel experiment is a subsequent declared dataset configuration, not functionality assumed to exist already.

Required local check from `/home/dat/HPE`:

```bash
python -m unittest discover -s research_portfolio/_shared/runtime/tests -p test_quality_preservation_contracts.py -v
```

Runner help is available from `scripts/quality_preservation_teacher.py --help` and `scripts/quality_preservation_initializer.py --help`. A real launch still needs concrete permitted input paths, hash specification, data selection, budget/deadline and output directory; do not copy commands with guessed assets. Use fresh output directories. Research training needs `--teacher-manifest`, `--run-mode research`, and an independent validation allocation. Verified optimizer/RNG/epoch checkpoints support `--resume-training-dir`; a resume must match the original run's code/assets and training/validation arrays.

**GPU training:** the initializer CLI defaults to `--training-device cuda`; `cuda:0` or another CUDA index selects a specific GPU. Models, training inputs/targets and validation inputs/targets reside on that device in float32. CUDA unavailability raises an error rather than silently switching to CPU. `--training-device cpu` is an explicit initializer diagnostic option; the complete runner still requires CUDA for the frozen prior. The helper function retains a CPU default for isolated tests, while the CLI explicitly passes its CUDA default to every learned family, including the direct endpoint control.

Training checkpoints now use `initializer_training_v3`, retain CPU and training-device CUDA RNG states, and restore model/optimizer tensors onto the selected device. Resume preserves CPU-versus-CUDA execution mode; old v2 optimizer checkpoints must not be treated as v3. Training timings synchronize CUDA and include validation/checkpoint work. Training remains full batch with full-precision rotation operations; benchmark memory on a bounded batch before a 10k-pose run. No mixed precision or shortened teacher schedule is introduced by this change.

**Training overhead:** `--checkpoint-every 25` is the default; optimizer/RNG resume state is written atomically every 25 epochs and at normal completion. Validation and best-weight selection still run every epoch. An abrupt failure can lose up to 24 completed epochs since the last periodic save; use `--checkpoint-every 1` when that recovery window is unacceptable. Train/validation scalar checks share one GPU-to-host transfer per epoch. This changes synchronization and save frequency, not the objective, sample allocation, update budget, precision or selection schedule. The [local paired benchmark](initializer_speed_benchmark_20261108.json) records timings and exact selected-weight parity; it does not measure teacher generation or predict T4/L4 speed.

Local verification on 8 November: 16 focused tests passed, including a real CUDA synthetic training/validation/resume test on an RTX 3050 Ti Laptop GPU. This verifies device handling, not T4/L4 throughput or research quality.

## Material Passport

- Origin skill/workflow: academic-research-suite / experiment-agent.
- Origin mode: plan; origin date: 8 November 2026.
- Verification status: experimental outcome UNVERIFIED. The audited code is corrected and exercised by CPU regression checks; no corrected research training or full GPU prior replay has run.
- Author decisions: the user requested the quality-preservation plan, implementation repairs, clearer safeguards and larger-data training. Numerical scientific margins, exact data allocation and compute budget remain proposed.
- Scope: direction 1, single-frame image-conditioned human pose/mesh recovery.

## Objective and primary question

Reduce complete-system inference time while preserving the recovery quality of a frozen, released PoseRFM prior. Start by learning better source initialization and retaining real refinement. Study aggressive flow compression only after establishing this baseline.

**RQ:** Can a seed-conditioned source initializer reach an accurate, observation-consistent pose with fewer source-optimization updates than the strongest matched conventional initializer?

**H1:** Learned initialization improves quality at a fixed refinement budget, or reaches matched quality sooner. **H2:** Short real refinement corrects initializer errors better than direct prediction alone. **H3:** Seed conditioning preserves useful alternative solutions. **H4, optional later:** a shorter/student flow retains the preceding gains. Each hypothesis gets a separate outcome; H4 is not required for H1–H3.

Input: fixed image-derived keypoints/confidences and common camera/shape initialization, plus an inference seed. Output: fitted body pose/mesh and optional alternative hypotheses. The method's target is geometry recovery, not photographic image reconstruction.

## Evidence motivating the sequence

The [research brief](RESEARCH_BRIEF.md) owns the literature and numerical benchmark interpretation. Existing [official comparison](../_shared/results/official_comparison/20261019T122639Z-official/results/analysis.md) shows prior-strength and pipeline confounds, failed quality/diversity gates, and little demonstrated student advantage over a raw short solver. The [response-distillation pilot](../_shared/results/distillation_pilot_v2/report.md) improved an internal training metric without improving downstream recovery. These remain results to report, not experiments to erase or repeat until favorable.

The candidate below extends [P11: amortized inversion](proposals/documents/11_amortized_inversion.md). It is not a claim of first amortized inference, first geometric flow or guaranteed quality preservation.

## Stage 0 — Freeze measurement and the data boundary

Tasks:

- Pin the released PoseRFM checkpoint, official source revision, body model, 21 modeled joint rotations, evaluator joint/vertex sets, camera convention, rotation representation, environment and precision.
- Record actual baseline integration method/step count and outer optimizer/update budget. Treat the reference as the pinned implementation; do not assume every task uses 100 steps because an earlier pilot did.
- Separate the native EHF prior-fitting comparison from complete image-system evaluation on 3DPW. For each, fix detector/checkpoint, confidence handling, initialization, data preprocessing and metric reductions.
- Audit prior EHF/3DPW/AMASS access. Split original subjects/recordings or component datasets before sampling poses. Do not relabel reused evaluation as untouched confirmation. Use training-only development/calibration allocations; EHF is an external evaluation panel, not a source of initializer training labels.
- Write a manifest identifying permitted train/development/calibration/confirmation members and overlap with source conversions or pretrained-model training data where known. A pretrained model's unknown training exposure remains unknown.
- Measure a small development-only baseline to estimate label-generation/training/evaluation cost and practical variability. Select an independent confirmation allocation and sample size using development variability, the practical margin and the available independent groups; do not count adjacent frames as independent subjects.

Outputs: baseline/data manifests, evaluator specification, exposure report, measured cost forecast and a proposed launch budget.

**Advance when:** baseline semantics and authorized data are explicit, representative outputs are finite, and differences between published and local reproduction are documented. Missing confirmation data permits exploratory development only.

## Stage 1 — Establish the strong-prior solver frontier

Keep the released prior frozen. Use identical observations, camera/shape initialization, hypotheses and seeds across paired conditions.

| Factor | Proposed development conditions | Purpose |
|---|---|---|
| Flow integration | Pinned reference, then approximately 100/50/20/8 steps where applicable | Isolate numerical approximation error |
| Source optimization | Reference budget, then 0/5/10/20 updates or a measured subset | Isolate convergence cost |
| Conventional initializer | Official initializer and existing backward-initialization alternative | Establish a strong learning-free control |
| Solver | One common pinned solver initially | Avoid attributing a solver change to initialization |

Do not run an exhaustive Cartesian product immediately. First screen integration budgets under the reference fitting budget; then screen fitting budgets at the surviving integration settings. Freeze the same development selection rule for all candidates. Retain failed/nonfinite cells and account for their cost.

Measure pose/mesh error, observed fit, plausibility and full latency. Keep solver-only timing as a diagnostic. Record complete-system batch-one median/P95 and batch throughput separately; synchronize accelerator timings.

**Advance when:** there is a measured quality–time frontier and a realistic fitting bottleneck. If a simple shorter solver already meets the objective, preserve that result and require learning to improve on it.

## Stage 2 — Build training-only teacher tuples

Freeze the strong teacher before generating labels. Begin with projected AMASS poses under varied cameras, keypoint noise, missing observations and confidence patterns. This trains an observation-conditioned module; it does not establish RGB-domain generalization.

For each condition, save observation/camera/shape data, initial random seed/source, optimized source, generated endpoint, convergence status, objective components and compute. Keep seed-specific teacher solutions rather than averaging incompatible alternatives. Save all attempts; retain rejection reasons separately from accepted training tuples.

Avoid two forms of target leakage: the predictor must not receive hidden ground-truth coordinates, and all mask/noise/camera generation for confirmation must remain outside training/tuning. Teacher endpoints are solver outputs, not ground truth; use underlying known training geometry as a separately labeled supervision option.

Use a bounded development pilot to choose whether synthetic evidence covers the detector's actual error pattern. Any real-image fine-tuning is a separately declared condition with its own train/evaluation boundary.

**Advance when:** tuples round-trip with hashes, seed/target lineage is intact, train and evaluation sources are disjoint under the adopted grouping, and a sample of labels passes the stated plausibility/fit checks.

## Stage 3 — Learn initialization while retaining the original prior

Candidate pipeline:

\[
y,\epsilon\;\xrightarrow{g_\phi}\;z_0
\;\xrightarrow{\text{frozen PoseRFM}}\;X_0
\;\xrightarrow{\text{bounded source refinement}}\;\hat X.
\]

The network emits a valid **source** on the articulated rotation manifold. A source is not an endpoint pose. Camera/shape optimization follows the same rule and budget as the comparison method; an optional learned camera/shape branch would be a separate ablation.

Begin with source/endpoint supervision and observation-fit losses, explicitly separating their contributions. Geodesic rotation loss and forward-kinematic joint/mesh losses measure complementary aspects of recovery. Source targets can be non-identifiable; compare source-only, endpoint-only and combined supervision rather than assuming one source is uniquely correct.

Train deterministic and seed-conditioned initializers with matched data and architecture. Track seed sensitivity and whether distinct plausible teacher modes survive. Preserve geometry/plausibility alongside diversity; maximizing pairwise spread alone is not the objective.

Required comparisons:

| Condition | What it tests |
|---|---|
| Official/backward initializer + frozen prior + refinement | Learning-free quality–time frontier |
| Deterministic initializer + same prior/refinement | Value of amortized initialization |
| Seed-conditioned initializer + same prior/refinement | Value of seed conditioning |
| Learned initializer with zero versus short refinement | Whether actual optimization restores quality |
| Direct endpoint predictor with a clearly defined pose-space evaluation/refinement | Whether source prediction is necessary |
| Matched DPoser-body and inexpensive fitting controls | Whether acceleration remains competitive beyond its teacher |

Keep hypotheses and time budgets explicit. Evaluate refinement update counts separately from integration steps. Test ordinary images, occlusion, noisy observations and held-out corruption/camera regimes.

**Advance when:** the initializer improves the strong learning-free frontier, and its gain survives real detected evidence. If it only helps synthetic projections, report that boundary and address the domain mismatch before promotion.

## Stage 3a — Fit-trained correction of the source mixture

Adopted 2026-11-09. The primary initializer objective is reprojection after a short D-Flow search. A geodesic copy of the fully optimized source is optional and does not select the checkpoint. The released PoseRFM prior stays frozen.

The local teacher builds its start in `tpose_initializer`: identity rotations, one 100-step PoseRFM pass, then a mix with random source noise using weights \(\sqrt{0.25}\) and \(\sqrt{0.75}\). `fit_source` then runs 200 Riemannian Adam updates. The published image fitter encodes a CLIFF pose instead of the identity, mixes with weights \(\sqrt{0.75}\) and \(\sqrt{0.25}\), and runs 400 updates. The learned model replaces that fixed mixture with a tangent correction.

### Synthetic mechanism test

No new test download. Hold out subjects and recordings from the permitted AMASS training components already on disk. Do not use EHF, HumanEva, HPS, or the reserved AMASS test components `SSM_synced` and `Transitions_mocap` to choose the budget or the checkpoint.

1. Build the uncorrected mixture exactly as the pinned initializer does.
2. Predict a tangent correction to that mixture. Shape and camera stay fixed, because this synthetic camera is known and shape is held at the current default.
3. Apply the correction with the exponential map, run 3 D-Flow updates, and minimize reprojection after the third update. Keep the trajectory penalty already inside `fit_source`.
4. Use the same Euler step count for training and inference. Initial candidate: 20 steps, so one example backpropagates through 3 × 20 integrations.
5. Measure memory and time on 1 example, then on a batch of 4, before any larger run. Train in minibatches. The stored-array full-batch initializer loop does not apply.
6. Keep the uncorrected mixture at the same 3 updates and 20 steps. The correction has work to do only while that control remains visibly worse than the 200-update teacher. If the control is already close, reduce the budget to 8 steps or 2 updates until a gap exists.

Select the checkpoint by validation reprojection after that same short budget. Report the reprojection, synthetic joint error, and time against the uncorrected short run and the 200-update teacher.

### Image-estimate correction

Run this only after the synthetic comparison shows a gap. Replace the identity pose with a CLIFF or CameraHMR body pose produced by the same detector used at test time. Also predict small shape and camera residuals.

The quantitative test set is **EHF**: 100 images and their scan registrations, from the SMPL-X release. It is an evaluation panel, not a training source. Download it before the image run and leave it untouched during synthetic tuning. ViTPose-H weights and the CLIFF checkpoint `hr48-PA53.7_MJE91.4_MVE110.0_agora_val.pt` are model assets required to evaluate EHF; they are not the test set. 3DPW images are a later in-the-wild protocol. HPS is the denoising set and is not required for this stage.

Compare three paired conditions on EHF: the image estimate plus its published mixture, the same start plus the learned correction, and the full 400-update D-Flow fit. Carry the step count and update count over from the synthetic result. Train and test with the same detector.

## Stage 4 — Adaptive computation and fallback

Only after a fixed-budget candidate works, test a development-calibrated router that allocates additional updates to difficult inputs. Candidate signals are observation residuals, solver progress, numerical stability and geometry checks. Router fitting uses development/calibration only; it cannot inspect evaluator-only 3D truth.

Report routing/fallback rates by corruption group, all rejected attempts, mean and tail latency, and the final quality distribution. Compare against a fixed-budget method at equal total compute. A low 2D reprojection residual does not establish correct depth, pose or calibrated uncertainty.

Fallback to the pinned original procedure is an engineering safeguard. It does not guarantee ground-truth quality, and any failed fast attempt remains part of the latency. If claiming preservation relative to the exact baseline, define and evaluate the actual fallback procedure and initialization; a warm-started rerun is not automatically the original baseline output.

## Stage 5 — Optional student/short-flow branch

Proceed only if frozen-prior integration remains the material bottleneck after initialization/refinement improvements.

- Distill the released strong prior and retain a raw short-solver control.
- Decrease steps progressively rather than choosing four as a fixed goal.
- Compare endpoint/rotation, forward-kinematic geometry, observation fit and seed-paired multi-hypothesis training signals.
- Evaluate behavior after actual refinement. Test task-gradient/update diagnostics near states visited during fitting, not only random prior sources.
- Treat derivative/Jacobian matching as an optional mechanism ablation because the earlier response objective did not improve recovery.
- Evaluate a training objective through a few refinement updates only after measuring its memory and label/training cost. It is a candidate, not an established remedy.

**Advance when:** the student improves the frozen-prior frontier under matched observations and budgets. If it loses useful modes, observed fit or downstream optimization behavior, retain the frozen prior and report the compression failure.

## Quality and contribution decisions

**All values below are proposed for author review.** Ratify margins, the primary operating point and the statistical procedure before confirmation; do not adjust them after seeing final results.

Primary image-quality endpoints: PA-MPJPE and PA-MPVPE, with unaligned/root-relative errors reported separately. Proposed initial noninferiority margin: **+1 mm** for each aligned endpoint relative to the pinned quality reference, subject to development-based justification. Show paired differences and upper confidence bounds against that margin; a nonsignificant difference is not evidence of equivalence.

Primary acceleration endpoint: complete-system batch-one latency at the selected operating point. Proposed practical target: **at least 2× lower median latency** than the strongest matched reduced-step control, with a paired uncertainty interval excluding no improvement. Report P95, memory and throughput. A teacher-relative speedup alone does not establish a contribution over a faster simple control.

For a generative claim, additionally retain per-mask hidden/visible error within the proposed 5% relative band and APD at least 90% of the matched reference, with plausibility/coverage diagnostics and all hypotheses counted. Near-zero reference errors require predeclared absolute tolerances. These bands are engineering checks, not posterior-calibration guarantees. A deterministic-only result can remain useful but must explicitly narrow its claim.

Competitive quality also requires examining whether DPoser or a matched deterministic refinement dominates the resulting frontier. Preserve the paper's comparison protocols; do not rank EHF against 3DPW or GT-2D refinement against detected-image evidence.

Use paired sequence/recording-group uncertainty estimates, report per-condition tails/failures and repeat the strongest learned comparisons across at least three training seeds if the adopted budget supports it. EHF's single-subject panel cannot establish between-subject generalization. Choose one primary condition; report secondary sweeps without selecting a favorable final-test cell.

Count teacher generation, training, tuning, detection, initialization, forward/backward flow calls, camera/shape fitting, refinement, routing, conversion and failures. Report amortization break-even only when per-query savings are positive.

## Implementation and expected artifacts

Working directory: `/home/dat/HPE`. Inspect existing official comparison and inference machinery before adding code: [official protocol](../../protocol/official_comparison.md), [inference protocol](../../protocol/inference_colab.md), [existing proposals](proposals/README.md). Record departures from legacy code rather than assuming it implements this plan.

Entry points now exist: `scripts/quality_preservation_teacher.py` and `scripts/quality_preservation_initializer.py`, through root compatibility links to shared runtime. They implement corrected tuple generation and a source-only supervised initializer baseline. Endpoint/geometry/observation-loss ablations and complete image-system timing remain additional experimental work. Freeze a concrete validated configuration and a bounded launch package before execution; existence of a runner does not establish scientific readiness.

For a later adopted run, use a unique `results/fast_rfm_quality_<run_id>/` directory, leaving old outputs unchanged. Proposed outputs: `run_manifest.json`, split/exposure manifests, environment/source/checkpoint hashes, teacher index with rejection records, resumable checkpoints, training history, per-example/per-seed metric and timing tables, failure log, quality–latency figures and `REPORT.md`. Store licensed data through paths/hashes rather than redistributing it.

Monitoring for any later remote run: explicit wall-clock deadline and GPU-hour budget, progress/heartbeat and metric logs, periodic resumable checkpoints, retrieval/hash verification and task-owned runtime shutdown. Codex remaining percentage is currently unavailable in this planning session; it cannot be monitored or inferred. A future Colab launch must use an independent runtime deadline unless that percentage becomes available, and obey the repository's below-10% shutdown rule. No remote runtime is used by this plan.

## Execution checklist and stop conditions

- [ ] R0–R1. Pass regression checks and regenerate/replay a fresh corrected tuple smoke batch.
- [ ] 0. Freeze baseline, evaluator, data ownership/exposure, practical margins and budget.
- [ ] 1. Measure the strong-prior solver/iteration frontier on permitted development data.
- [ ] 2. Produce verified training-only seed-specific teacher tuples.
- [ ] 3. Train on the larger grouped dataset (target >=10k unique poses / 10 subjects / 50 recordings); compare initialization and real refinement against matched controls with validation-selected checkpoints.
- [ ] 3a. Train the tangent correction by reprojection after 3 D-Flow updates on held-out synthetic poses. Keep the uncorrected mixture at the same short budget. Move to an image estimate only if that control is still visibly worse than the long teacher.
- [ ] 3b. Download EHF and leave it untouched. Evaluate the image-estimate correction only after 3a shows a gap, using ViTPose-H and the named CLIFF checkpoint.
- [ ] 4. Add adaptive compute only if it improves the fixed-budget comparison.
- [ ] 5. Attempt student compression only if integration remains a bottleneck.
- [ ] 6. Freeze one candidate and evaluate eligible confirmation data once.
- [ ] 7. Report positive, negative, partial and failed outcomes with full costs.

Simplify or stop a branch when simple solvers match it, the seed is ignored, recovery worsens after refinement, gains vanish on real detected evidence, fallback dominates runtime, or no defensible confirmation set exists. A useful initializer does not require a successful compressed flow. No quality-preserving improvement is established until the paired measurements support it.

This document authorizes no experiment by itself. The present task fixes implementation and clarifies the plan. Fresh tuple generation, data acquisition, research training, protected evaluation and remote execution remain future work; code verification does not establish research quality.
