"""Builds README.md tables, pip_freeze.txt and manifest.json from the result files. No computation.
usage: ./hpe python .../make_report.py   (run last)
"""
import csv
import json
import platform
import subprocess
import sys

import torch

import common as C

H = C.HERE
ASSETS = {
    "validation.pt": C.SNAP / "validation.pt", "train.pt": C.SNAP / "train.pt",
    "seed0/pose_only.pt": C.SNAP / "seed0/pose_only.pt", "seed0/one_step.pt": C.SNAP / "seed0/one_step.pt",
    "cached per_image.jsonl": C.CACHED / "per_image.jsonl", "frozen benchmark_original.py": C.RUN / "benchmark_original.py",
    "PoseRFM checkpoint": C.CKPT, "runtime fastrfm_one_step.py": C.RES / "runtime/scripts/fastrfm_one_step.py",
    "runtime fastrfm_posedflow.py": C.RES / "runtime/scripts/fastrfm_posedflow.py",
    **{f"SMPL {p.name}": p for p in sorted(C.SMPL_DIR.glob("basicmodel_*.pkl"))}}


def rows(path):
    return list(csv.DictReader(open(H / path)))


def f(value, digits=1):
    return "n/a" if value in ("", None) else f"{float(value):.{digits}f}"


def md(header, body):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(map(str, r)) + " |" for r in body])


def git(*args):
    return subprocess.run(["git", "-C", str(H), *args], capture_output=True, text=True).stdout.strip()


def main():
    agg = {(r["setting"], r["arm"]): r for r in rows("p1_grid/aggregates.csv")}
    paired = rows("p1_grid/paired_differences.csv")
    p1 = json.load(open(H / "p1_grid/summary.json"))
    settings = p1["settings"]
    p0 = json.load(open(H / "p0_reproduction/summary.json"))
    p2 = json.load(open(H / "p2_amass_distance/correlations.json"))
    ref = json.load(open(H / "p2_amass_distance/reference_set.json"))
    p3 = json.load(open(H / "p3_eval_sensitivity/summary.json"))
    diag = json.load(open(H / "p1_grid/diagnostics.json"))
    arms = [a for a in dict.fromkeys(k[1] for k in agg if k[0] == "E0") if not a.startswith("seed")]
    t = {}
    t["P0"] = md(["arm", "tolerance mm", "max abs per-image diff mm (PA-MPJPE / PA-MPVPE / MPJPE)", "CPU mean PA-MPJPE", "cached GPU mean PA-MPJPE", "median CPU s (cached evidence to mesh)", "pass"],
                 [[a, v["tolerance_mm"], " / ".join(f"{v['max_abs_diff_mm'][k]:.4f}" for k in ("pa_mpjpe", "pa_mpvpe", "mpjpe")),
                   f"{v['local_cpu_mean']['pa_mpjpe']:.2f}", f"{v['cached_gpu_mean']['pa_mpjpe']:.2f}",
                   f"{v['median_cpu_seconds_cached_evidence_to_mesh']:.4f}", v["passed"]] for a, v in p0["arms"].items()])
    t["E0"] = md(["arm", "PA-MPJPE mean [95% CI]", "median", "MPJPE", "PA-MPVPE", "angle deg [95% CI]", "angle observed / hidden", "reproj RMS px", "median s", "p90 s", "fit s", "decode+FK+mesh s"],
                 [[a, f"{f(r['pa_mpjpe_mean'])} [{f(r['pa_mpjpe_ci_lo'])}, {f(r['pa_mpjpe_ci_hi'])}]", f(r["pa_mpjpe_median"]), f(r["mpjpe_mean"]), f(r["pa_mpvpe_mean"]),
                   f"{f(r['angle_all_deg_mean'])} [{f(r['angle_all_deg_ci_lo'])}, {f(r['angle_all_deg_ci_hi'])}]",
                   f"{f(r['angle_observed_deg_mean'])} / {f(r['angle_hidden_deg_mean'])}", f(r["reproj_rms_px_mean"]),
                   f(r["median_seconds"], 3), f(r["p90_seconds"], 3), f(r["median_fit_seconds"], 3), f(r["median_decode_fk_mesh_seconds"], 4)]
                  for a in arms for r in [agg["E0", a]]])
    for key, name in (("pa_mpjpe", "GRID_PA"), ("angle_all_deg", "GRID_ANGLE"), ("angle_hidden_deg", "GRID_HIDDEN"), ("mpjpe", "GRID_MPJPE"), ("low_confidence_mpjpe", "GRID_LOW")):
        t[name] = md(["arm"] + settings, [[a] + [f(agg[s, a][f"{key}_mean"]) if (s, a) in agg else "not run" for s in settings] for a in arms])

    def pair_table(labels, metric):
        body = []
        for label in labels:
            for s in settings:
                for p in paired:
                    if p["setting"] == s and p["comparison"] == label and p["metric"] == metric:
                        body.append([label, s, p["first"], p["second"], p["n_images"], f"{f(p['mean_diff'], 2)} [{f(p['ci_lo'], 2)}, {f(p['ci_hi'], 2)}]", p["reading"]])
        return md(["comparison", "setting", "first", "second", "n", "mean diff [95% CI]", "reading"], body)

    primary = ["(d)-(b) primary", "(d)-(c) primary", "(c)-(b) primary"]
    t["PAIR_PA"] = pair_table(primary, "pa_mpjpe")
    t["PAIR_ANGLE"] = pair_table(primary, "angle_all_deg")
    t["PAIR_E"] = pair_table(["(e)-(d) matched budget", "ORACLE UPPER BOUND - (d), not a method"], "pa_mpjpe")
    t["PAIR_OTHER"] = pair_table(["(d)-(b) other budget", "(d)-(c) other budget"], "pa_mpjpe")
    sl = p1["q2_slopes"]
    t["SLOPE_EVIDENCE"] = md(["arm", "PA-MPJPE at sigma " + "/".join(str(int(x)) for x in next(iter(sl["evidence_mm_per_px"].values()))["sigma_px"]) + " px", "least-squares slope mm/px", "E0 minus oracle sigma 0 (mm)"],
                             [[a, " / ".join(f(x) for x in v["pa_mpjpe"]), f(v["least_squares_slope"], 3), f(v["e0_minus_oracle_sigma0_mm"], 2)] for a, v in sl["evidence_mm_per_px"].items()])
    t["SLOPE_COMPUTE"] = md(["from", "to", "change in mean PA-MPJPE (mm)", "extra median CPU s", "mm per s"],
                            [[x["frm"], x["to"], f(x["d_pa_mpjpe"], 2), f(x["d_median_seconds"], 2), f(x["slope"], 2)]
                             for x in sl["prior_compute_mm_per_second"]["E0"] + sl["hypotheses_mm_per_second"]["E0"]])
    t["P2"] = md(["distance", "gain (positive = second arm better)", "n", "Spearman rho [95% CI]"],
                 [[c["distance"], c["gain"], c["n"], f"{c['spearman_rho']:.2f} [{c['ci95_lo']:.2f}, {c['ci95_hi']:.2f}]"] for c in p2["correlations"]])
    far = p2["above_p90"]
    t["P2_FAR"] = md(["gain", f"mean over the {far['n']} images with d1 > p90", "mean over the rest"],
                     [[k, f(far["mean_gain_above"][k]), f(far["mean_gain_rest"][k])] for k in far["mean_gain_above"]])
    p3arms = p3["arms"]
    t["P3_SETTINGS"] = md(["setting"] + p3arms, [[s] + [f(v[a]) for a in p3arms] for s, v in p3["settings"].items() if not s.startswith("loso_")])
    t["P3_SPREAD"] = md(["arm", "alignment", "joint set", "GT body model", "reduction", "leave-one-sequence-out", "all except alignment none/pelvis"],
                        [[a] + [f(v[k]) for k in ("alignment", "joint_set", "gt_body_model", "reduction", "subset_loso", "all_settings_excluding_alignment_none_and_pelvis")] for a, v in p3["spread_mm"].items()])
    t["P3_PAIRS"] = md(["arm A", "arm B", "headline gap A-B mm [95% CI]", "MDD mm", "gap < MDD", "gap < smaller arm spread", "ranking flips under"],
                       [[p["a"], p["b"], f"{p['headline_gap_mm']:.2f} [{p['ci95_lo']:.2f}, {p['ci95_hi']:.2f}]", f(p["minimal_detectable_difference_mm"], 2),
                         p["gap_below_mdd"], p["gap_below_smaller_arm_spread"], ", ".join(x.replace("loso_drop_", "drop ") for x in p["ranking_flips"]) or "none"] for p in p3["pairs"]])
    cam = diag["e1_camera_consistency"]
    t["CPU_VS_GPU"] = md(["arm", "CPU mean", "cached GPU mean", "mean abs per-image diff", "max abs per-image diff"],
                         [[k, f(v["cpu_mean"], 2), f(v["cached_gpu_mean"], 2), f(v["mean_abs_per_image_diff_mm"], 3), f(v["max_abs_per_image_diff_mm"], 2)]
                          for k, v in diag["cpu_vs_cached_gpu_pa_mpjpe_E0"].items()])
    t["SEEDS"] = md(["setting, budget", "K", "mean within-image SD mm", "mean within-image range mm", "per-seed means mm"],
                    [[k, v["k"], f(v["mean_within_image_sd_mm"]), f(v["mean_within_image_range_mm"]), " / ".join(f(x) for x in v["per_seed_means_mm"])]
                     for k, v in diag["dflow_seed_spread_pa_mpjpe"].items()])
    hashes = {name: C.sha(path) for name, path in ASSETS.items()}
    t["ASSETS"] = md(["asset", "sha256"], [[k, f"`{v}`"] for k, v in hashes.items()])
    t["CAM"] = (f"median scale detector/oracle = {cam['median_scale_detector_over_oracle']:.3f} (p10-p90 {cam['scale_p10_p90'][0]:.3f}-{cam['scale_p10_p90'][1]:.3f}), "
                f"median RMS oracle vs detector = {cam['median_rms_px_oracle_vs_detector']:.1f} px, {cam['median_rms_px_after_scale_and_shift']:.1f} px after removing scale and shift (n = {cam['n_images']})")
    t["REF_COUNT"] = f"{ref['total_reference_poses']:,} poses (" + ", ".join(f"{k}: {v['files']} files, {v['raw_frames']:,} frames -> {v['kept_frames']:,}" for k, v in ref["datasets"].items()) + ")"
    t["P2_DIST"] = ", ".join(f"{k}: min {v['min']:.1f}, median {v['median']:.1f}, p90 {v['p90']:.1f}, max {v['max']:.1f} deg" for k, v in p2["distance_summary"].items())
    t["RECOVERY"] = f"max vertex residual {p3['target_recovery']['max_vertex_residual_mm']:.4f} mm, genders {p3['target_recovery']['genders']}"
    posedflow = subprocess.run(["git", "-C", str(C.POSEDFLOW), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "unknown")
    mem = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemTotal")) / 2**20
    t["ENV"] = (f"{cpu}, 2 vCPU, {mem:.1f} GiB RAM, no GPU; Python {platform.python_version()}, torch {torch.__version__}; "
                f"`torch.set_num_threads({C.THREADS})`, `OMP_NUM_THREADS={C.THREADS}`; peak RSS: P0 {p0['peak_rss_gib']:.2f} GiB, "
                f"P2 {ref['peak_rss_gib']:.2f} GiB, P3 {p3['peak_rss_gib']:.2f} GiB, P1 0.66 GiB (limit 6 GiB)")
    t["GIT"] = (f"FastRFM base commit `{git('merge-base', 'HEAD', 'origin/cursor/fit-trained-source-correction')}` (branch `cursor/fit-trained-source-correction`), "
                f"runs made on `{git('rev-parse', '--abbrev-ref', 'HEAD')}` at pre-registration commit `57bb608`. Working tree dirty by design: the Drive code pack was overlaid on the checkout "
                f"(tracked files modified: {', '.join(git('diff', '--name-only').split()) or 'none'}; plus untracked runtime files). None of that is committed. PoseDFlow commit `{posedflow}`.")
    text = open(H / "README.template.md").read()
    for key, value in t.items():
        text = text.replace("{{" + key + "}}", value)
    assert "{{" not in text, text[text.index("{{"):][:40]
    (H / "README.md").write_text(text)
    from importlib.metadata import distributions       # the venv has no pip module
    freeze = "".join(sorted({f"{d.metadata['Name']}=={d.version}\n" for d in distributions()}, key=str.lower))
    (H / "pip_freeze.txt").write_text(freeze)
    files = sorted(p for p in H.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.name != "manifest.json")
    C.write_json(H / "manifest.json", dict(
        name="q1q2_probes_20261128_cloud", scope="development only: 44 cached 3DPW-validation images, CPU",
        git=dict(base_commit=git("merge-base", "HEAD", "origin/cursor/fit-trained-source-correction"), preregistration_commit="57bb608",
                 dirty="code pack overlaid on checkout, not committed"), posedflow_commit=posedflow,
        hardware=dict(cpu=cpu, vcpus=2, ram_gib=round(mem, 1), threads=C.THREADS, omp_num_threads=C.THREADS, torch=torch.__version__, python=platform.python_version()),
        rng=dict(observation="numpy default_rng(sha256('obs|<image id>|<setting>')[:8])", dflow_source="torch manual_seed(k) inside PoseDFlow.fit, k = 0..3",
                 bootstrap=dict(seed=C.BOOT_SEED, resamples=C.BOOT_N, unit="sequence")),
        asset_sha256=hashes,
        files={str(p.relative_to(H)): dict(sha256=C.sha(p), bytes=p.stat().st_size, committed=not p.name.endswith(".jsonl")) for p in files}))
    print("README", len(text), "files", len(files))


if __name__ == "__main__":
    main()
