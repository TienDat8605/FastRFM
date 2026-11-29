"""P1: prior choice x keypoint error model grid. Resumable; rows are appended to
p1_grid/rows.jsonl and fitted parameters (not meshes) are kept outside the repo in PRED_DIR.

usage: ./hpe python .../p1_grid.py [--settings E0,E1_s0,...] [--extra-budgets 100x20@E0] [--k 4]
"""
import argparse
import json
import time

import numpy as np
import torch

import common as C

SETTINGS = ["E0", "E1_s0", "E1_s10", "E1_s20", "E2_p0.3", "E1_s5", "E2_p0.6"]   # priority order
BUDGETS = [(20, 2), (50, 2), (100, 4)]            # (updates, steps), driver naming pose_rfm_{updates}x{steps}
K_BUDGETS = [(20, 2), (50, 2)]
INVALID_CAMERA_GROUPS = {"outdoors_crosscountry_00"}    # target pelvis behind the camera (z<0): no projection


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--settings", default=",".join(SETTINGS))
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--extra", default="100x20@E0", help="comma list of UPDATESxSTEPS@SETTING single-seed arms")
    p.add_argument("--limit", type=int)
    p.add_argument("--out", default=str(C.HERE / "p1_grid/rows.jsonl"))
    args = p.parse_args()
    driver = C.frozen_driver()
    cases = C.load_cases()[:args.limit]
    body = C.make_body()
    students = C.load_students()
    flow = C.make_flow(body)
    extra = {}
    for item in filter(None, args.extra.split(",")):
        budget, setting = item.split("@")
        extra.setdefault(setting, []).append(tuple(map(int, budget.split("x"))))
    done = set()
    try:
        for line in open(args.out):
            row = json.loads(line)
            done.add((row["setting"], row["id"]))
    except FileNotFoundError:
        pass
    C.PRED_DIR.mkdir(parents=True, exist_ok=True)
    stream = open(args.out, "a")

    for setting in args.settings.split(","):
        pred_path = C.PRED_DIR / f"p1_{setting}.pt"
        store = torch.load(pred_path, weights_only=True) if pred_path.exists() else {}
        for case in cases:
            if (setting, case["id"]) in done:
                continue
            if setting != "E0" and case["group"] in INVALID_CAMERA_GROUPS:
                continue
            start = time.perf_counter()
            evidence = C.make_evidence(case, setting)
            prep = time.perf_counter() - start
            rows = []

            def record(arm, prediction, fit_seconds, **more):
                tick = time.perf_counter()
                with torch.no_grad():
                    joints, vertices = body(prediction)
                decode = time.perf_counter() - tick
                row = dict(setting=setting, id=case["id"], group=case["group"], arm=arm,
                           prep_seconds=prep, fit_seconds=fit_seconds, decode_seconds=decode,
                           seconds=prep + fit_seconds + decode,
                           **driver.metrics(joints, vertices, case["target"], evidence["mask"], evidence["confidence"]),
                           **C.extra_metrics(prediction, joints, case["target"], evidence), **more)
                rows.append(row)
                store[f"{arm}|{case['id']}"] = {k: prediction[k].detach().clone() for k in ("rotations", "betas", "translation")}
                return row

            def timed(fn):
                tick = time.perf_counter()
                result = fn()
                return result, time.perf_counter() - tick

            record("a_passthrough", evidence, 0.)
            for anchor in (.01, .1, 1.):
                record(f"b_geom3_anchor{anchor:g}", *timed(lambda: C.geometric_fit_anchor(evidence, body, 3, anchor)))
            for name, model in students.items():
                record(f"c_{name}", *timed(lambda: torch.no_grad()(model)(evidence)))
            fits = {}
            for updates, steps in BUDGETS + extra.get(setting, []):
                prediction, seconds = timed(lambda: flow.fit(evidence, steps, updates, native=False, seed=0))
                fits[updates, steps, 0] = (prediction, seconds)
                record(f"d_rfm_{updates}x{steps}", prediction, seconds, nfe=flow.last_nfe, source_seed=0)
            for updates, steps in K_BUDGETS:
                hypotheses = [fits[updates, steps, 0]]
                for seed in range(1, args.k):
                    hypotheses.append(timed(lambda: flow.fit(evidence, steps, updates, native=False, seed=seed)))
                tick = time.perf_counter()
                scores = [C.flow_objective(flow, h[0]) for h in hypotheses]
                select = time.perf_counter() - tick
                total = sum(h[1] for h in hypotheses) + select
                per_seed = []
                for seed, (prediction, seconds) in enumerate(hypotheses):
                    row = record(f"seed{seed}_rfm_{updates}x{steps}", prediction, seconds,
                                 source_seed=seed, adapter_objective=scores[seed])
                    per_seed.append(row["pa_mpjpe"])
                chosen = int(np.argmin(scores))
                record(f"e_rfm_{updates}x{steps}_K{args.k}_select", hypotheses[chosen][0], total,
                       chosen_seed=chosen, selection="adapter reprojection objective, no ground truth")
                oracle = int(np.argmin(per_seed))
                record(f"ORACLE_UPPER_BOUND_rfm_{updates}x{steps}_K{args.k}", hypotheses[oracle][0], total,
                       chosen_seed=oracle, selection="ORACLE UPPER BOUND: best PA-MPJPE of K, uses ground truth, not a method")
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            torch.save(store, pred_path)
            print(setting, case["id"], f"{time.perf_counter() - start:.1f}s rss={C.peak_rss_gib():.2f}GiB", flush=True)


if __name__ == "__main__":
    main()
