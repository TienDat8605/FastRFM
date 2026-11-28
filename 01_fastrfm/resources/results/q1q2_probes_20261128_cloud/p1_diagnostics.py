"""Diagnostics that qualify the P1 readings (no fitting, evaluation side only):
1. how consistent the oracle-derived E1 keypoints are with the evidence camera and the detector;
2. how far the CPU D-Flow fits are from the cached GPU fits per image, and the seed-to-seed spread.
usage: ./hpe python .../p1_diagnostics.py
"""
import json
from collections import defaultdict

import numpy as np

import common as C


def main():
    cases = C.load_cases()
    camera = []
    for case in cases:
        e, t = case["evidence"], case["target"]["joints"][1:22]
        depth_ok = bool((case["target"]["joints"][:, 2] > 0.1).all())
        row = dict(id=case["id"], group=case["group"], all_target_joints_in_front_of_camera=depth_ok,
                   min_target_depth_m=float(case["target"]["joints"][:, 2].min()))
        good = (e["mask"] & (e["confidence"] > .5)).numpy()
        if depth_ok and good.sum() >= 4:
            oracle = (t[:, :2] / t[:, 2:]).numpy()[good] * float(e["focal"])       # px relative to evidence centre
            detector = e["xy"].numpy()[good] * float(e["focal"])
            raw = np.sqrt(((oracle - detector) ** 2).sum(1).mean())
            o, d = oracle - oracle.mean(0), detector - detector.mean(0)
            scale = (o * d).sum() / (o ** 2).sum()                                 # detector ~ scale * oracle + shift
            fitted = np.sqrt(((scale * o - d) ** 2).sum(1).mean())
            row.update(n_joints=int(good.sum()), rms_px_oracle_vs_detector=float(raw), scale_detector_over_oracle=float(scale),
                       shift_px=float(np.linalg.norm(detector.mean(0) - scale * oracle.mean(0))),
                       rms_px_after_scale_and_shift=float(fitted))
        camera.append(row)
    usable = [r for r in camera if "scale_detector_over_oracle" in r]

    cached = defaultdict(dict)
    for line in open(C.CACHED / "per_image.jsonl"):
        r = json.loads(line)
        cached[r["method"]][r["id"]] = r["pa_mpjpe"]
    table = defaultdict(dict)
    for line in open(C.HERE / "p1_grid/rows.jsonl"):
        r = json.loads(line)
        table[r["setting"], r["arm"]][r["id"]] = r["pa_mpjpe"]
    versus = {}
    for arm, name in (("a_passthrough", "cliff"), ("b_geom3_anchor0.01", "geometry_3"), ("c_pose_only", "pose_only"),
                      ("d_rfm_20x2", "pose_rfm_20x2"), ("d_rfm_50x2", "pose_rfm_50x2"), ("d_rfm_100x4", "pose_rfm_100x4"),
                      ("d_rfm_100x20", "pose_rfm_100x20")):
        if ("E0", arm) in table:
            diff = np.array([table["E0", arm][i] - cached[name][i] for i in cached[name]])
            versus[name] = dict(cpu_mean=float(np.mean(list(table["E0", arm].values()))), cached_gpu_mean=float(np.mean(list(cached[name].values()))),
                                mean_abs_per_image_diff_mm=float(np.abs(diff).mean()), max_abs_per_image_diff_mm=float(np.abs(diff).max()))
    seeds = {}
    for (setting, arm), values in table.items():
        if arm.startswith("seed0_"):
            budget = arm.split("_", 1)[1]
            stack = np.array([[table[setting, f"seed{k}_{budget}"][i] for i in values] for k in range(8) if (setting, f"seed{k}_{budget}") in table])
            seeds[f"{setting}|{budget}"] = dict(k=len(stack), mean_within_image_sd_mm=float(stack.std(0, ddof=1).mean()),
                                                mean_within_image_range_mm=float(np.ptp(stack, 0).mean()),
                                                per_seed_means_mm=stack.mean(1).tolist())
    C.write_json(C.HERE / "p1_grid/diagnostics.json", dict(
        e1_camera_consistency=dict(
            note="oracle = target joints projected with the evidence camera as the prompt specifies; detector = cached E0 keypoints, "
                 "rows with mask and confidence > 0.5. A scale far from 1 means the evidence camera and the true camera disagree, so "
                 "sigma = 0 is not 'perfect evidence' for a fitter that cannot move the camera/translation.",
            n_images=len(usable), n_images_with_target_behind_camera=sum(not r["all_target_joints_in_front_of_camera"] for r in camera),
            groups_with_target_behind_camera=sorted({r["group"] for r in camera if not r["all_target_joints_in_front_of_camera"]}),
            median_rms_px_oracle_vs_detector=float(np.median([r["rms_px_oracle_vs_detector"] for r in usable])),
            median_scale_detector_over_oracle=float(np.median([r["scale_detector_over_oracle"] for r in usable])),
            scale_p10_p90=np.quantile([r["scale_detector_over_oracle"] for r in usable], [.1, .9]).tolist(),
            median_shift_px=float(np.median([r["shift_px"] for r in usable])),
            median_rms_px_after_scale_and_shift=float(np.median([r["rms_px_after_scale_and_shift"] for r in usable])),
            per_image=camera),
        cpu_vs_cached_gpu_pa_mpjpe_E0=versus, dflow_seed_spread_pa_mpjpe=seeds))
    print(json.dumps({k: v for k, v in json.load(open(C.HERE / "p1_grid/diagnostics.json"))["e1_camera_consistency"].items() if k != "per_image"}, indent=1))
    print(json.dumps(versus, indent=1)); print(json.dumps({k: v for k, v in seeds.items() if k.startswith(("E0", "E1_s0", "E2_p0.6"))}, indent=1))


if __name__ == "__main__":
    main()
