"""P0 reproduction gate: recompute cliff, geometry_1/2/3, pose_only, one_step on CPU from
validation.pt with the frozen driver's metrics() and compare per image with per_image.jsonl."""
import json
import platform
import time

import numpy as np
import torch

import common as C

driver = C.frozen_driver()
from scripts.fastrfm_one_step import geometric_fit

out = C.HERE / "p0_reproduction"
cases = C.load_cases()
body = C.make_body()
students = C.load_students()
cached = {}
for line in open(C.CACHED / "per_image.jsonl"):
    row = json.loads(line)
    cached[row["method"], row["id"]] = row

arms = {"cliff": lambda e: e,
        "geometry_1": lambda e: geometric_fit(e, body, 1),
        "geometry_2": lambda e: geometric_fit(e, body, 2),
        "geometry_3": lambda e: geometric_fit(e, body, 3)}
for name, model in students.items():
    arms[name] = lambda e, m=model: torch.no_grad()(m)(e)
tolerance = {name: .5 if name in students else .05 for name in arms}
keys = ("pa_mpjpe", "pa_mpvpe", "mpjpe", "low_confidence_mpjpe")
rows, worst = [], {}
for name, fn in arms.items():
    for case in cases:
        evidence = case.get("cliff_evidence", case["evidence"]) if name == "cliff" else case["evidence"]
        start = time.perf_counter()
        prediction = fn({k: v.clone() for k, v in evidence.items()})
        with torch.no_grad():
            joints, vertices = body(prediction)
        seconds = time.perf_counter() - start
        observed = case["evidence"]
        row = dict(id=case["id"], group=case["group"], method=name, cpu_seconds=seconds,
                   **driver.metrics(joints, vertices, case["target"], observed["mask"], observed["confidence"]))
        ref = cached[name, case["id"]]
        assert ref["status"] == "ok"
        for key in keys:
            if (row[key] is None) != (ref[key] is None):
                diff = float("inf")
            else:
                diff = 0. if row[key] is None else abs(row[key] - ref[key])
            row["absdiff_" + key] = diff
            row["cached_" + key] = ref[key]
            worst[name, key] = max(worst.get((name, key), 0.), diff)
        rows.append(row)
with open(out / "per_image.jsonl", "w") as stream:
    for row in rows:
        stream.write(json.dumps(row) + "\n")
summary = {}


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


for name in arms:
    mine = [r for r in rows if r["method"] == name]
    summary[name] = dict(
        tolerance_mm=tolerance[name],
        max_abs_diff_mm={k: worst[name, k] for k in keys},
        passed=all(worst[name, k] <= tolerance[name] for k in keys),
        local_cpu_mean={k: mean([r[k] for r in mine]) for k in keys},
        cached_gpu_mean={k: mean([r["cached_" + k] for r in mine]) for k in keys},
        n_low_confidence_images=sum(r["low_confidence_mpjpe"] is not None for r in mine),
        median_cpu_seconds_cached_evidence_to_mesh=float(np.median([r["cpu_seconds"] for r in mine])))
passed = all(s["passed"] for s in summary.values())
C.write_json(out / "summary.json", dict(
    gate_passed=passed, arms=summary,
    hardware=dict(cpu=platform.processor() or platform.machine(), threads=torch.get_num_threads(),
                  torch=torch.__version__, note="CPU timings from cached evidence; not comparable with cached L4 RGB-to-mesh latencies"),
    peak_rss_gib=C.peak_rss_gib()))
print(json.dumps(summary, indent=1))
print("P0 GATE", "PASSED" if passed else "FAILED")
