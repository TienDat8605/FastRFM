"""P2: per-image gain vs distance from an AMASS proxy reference set (exploratory, n = 44).

step 1 (--distances): exact blocked nearest-neighbour search, writes p2_amass_distance/distances.csv
step 2 (default):     joins distances with cached and P1 gains, writes correlations.json + scatter.png
usage: ./hpe python .../p2_amass_distance.py --distances ; ./hpe python .../p2_amass_distance.py
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

import common as C

OUT = C.HERE / "p2_amass_distance"
AMASS = Path(os.environ.get("Q1Q2_AMASS_DIR", Path.home() / "scratch/amass"))
DATASETS = ("CMU", "KIT", "BMLmovi")
STRIDE, BLOCK = 10, 20000


def rodrigues(aa):
    angle = aa.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    axis = aa / angle
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    K = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*aa.shape[:-1], 3, 3)
    s, c = angle.sin()[..., None], angle.cos()[..., None]
    return torch.eye(3) + s * K + (1 - c) * (K @ K)


def distances():
    cases = C.load_cases()
    query = torch.stack([c["target"]["rotations"][1:22] for c in cases]).float()      # 44,21,3,3
    best = torch.full((len(cases), 5), float("inf"))
    best_ref = [[None] * 5 for _ in cases]
    counts = {d: dict(files=0, skipped=0, raw_frames=0, kept_frames=0) for d in DATASETS}
    buffer, names = [], []

    def flush():
        nonlocal best
        if not buffer:
            return
        ref = rodrigues(torch.cat(buffer))                                          # N,21,3,3 float32
        label = np.concatenate(names)
        for start in range(0, len(ref), BLOCK):
            block = ref[start:start + BLOCK]
            trace = torch.einsum("qjab,njab->qnj", query, block)
            angle = torch.rad2deg(torch.acos(((trace - 1) / 2).clamp(-1, 1))).mean(-1)   # 44,n
            merged = torch.cat([best, angle], 1)
            best, index = merged.topk(5, dim=1, largest=False)
            for q in range(len(cases)):
                best_ref[q] = [best_ref[q][i] if i < 5 else str(label[start + i - 5]) for i in index[q].tolist()]
        buffer.clear(), names.clear()

    for dataset in DATASETS:
        for path in sorted((AMASS / dataset).rglob("*.npz")):
            with np.load(path) as data:
                if "poses" not in data.files:
                    counts[dataset]["skipped"] += 1
                    continue
                poses = data["poses"]
            kept = torch.from_numpy(poses[::STRIDE, 3:66].astype(np.float32)).reshape(-1, 21, 3)
            counts[dataset]["files"] += 1
            counts[dataset]["raw_frames"] += len(poses)
            counts[dataset]["kept_frames"] += len(kept)
            buffer.append(kept)
            names.append(np.array([f"{path.relative_to(AMASS)}#{i * STRIDE}" for i in range(len(kept))]))
            if sum(map(len, buffer)) >= 200000:
                flush()
        flush()
        print(dataset, counts[dataset], f"rss={C.peak_rss_gib():.2f}GiB", flush=True)
    OUT.mkdir(exist_ok=True)
    with open(OUT / "distances.csv", "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "group", "d1_deg", "d5_deg", "nearest_reference"])
        for case, row, ref in zip(cases, best, best_ref):
            writer.writerow([case["id"], case["group"], f"{row[0]:.4f}", f"{row.mean():.4f}", ref[0]])
    C.write_json(OUT / "reference_set.json", dict(
        datasets=counts, total_reference_poses=sum(c["kept_frames"] for c in counts.values()),
        stride=STRIDE, search="exact, blocked brute force (float32), mean geodesic angle over body joints 1..21, root excluded",
        file_rule="every *.npz with a 'poses' array under CMU/, KIT/, BMLmovi/ (the rule of generate_dataset_manifest "
                  "for the train split); the populated split_manifest.json was not in the packs, see README deviations",
        peak_rss_gib=C.peak_rss_gib()))


def spearman(x, y):
    from scipy.stats import rankdata
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def analyse():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(OUT / "distances.csv")))
    ids, groups = [r["id"] for r in rows], [r["group"] for r in rows]
    dist = {k: np.array([float(r[k]) for r in rows]) for k in ("d1_deg", "d5_deg")}
    cached = {}
    for line in open(C.CACHED / "per_image.jsonl"):
        r = json.loads(line)
        cached[r["method"], r["id"]] = r
    p1 = {}
    for line in open(C.HERE / "p1_grid/rows.jsonl"):
        r = json.loads(line)
        if r["setting"] == "E0":
            p1[r["arm"], r["id"]] = r

    def gain(table, a, b, key):
        return np.array([table[a, i][key] - table[b, i][key] if (a, i) in table and (b, i) in table else np.nan for i in ids])

    dflow = [a for a in ("d_rfm_100x20", "d_rfm_100x4") if (a, ids[0]) in p1]
    gains = {"cached: cliff - full_native [pa_mpjpe mm]": gain(cached, "cliff", "full_native", "pa_mpjpe"),
             "cached: cliff - geometry_3 [pa_mpjpe mm]": gain(cached, "cliff", "geometry_3", "pa_mpjpe")}
    for d in dflow:
        for label, arm in (("b", "b_geom3_anchor0.01"), ("c", "c_pose_only")):
            for key, unit in (("pa_mpjpe", "mm"), ("angle_all_deg", "deg")):
                gains[f"P1 E0: ({label}) {arm} - (d) {d} [{key} {unit}]"] = gain(p1, arm, d, key)
    members, draws = C.boot_indices(groups)
    result = dict(n_images=len(ids), n_sequences=len(members), note="exploratory; not an OOD detector; n=44 has little power",
                  distance_summary={k: dict(min=float(v.min()), median=float(np.median(v)), p90=float(np.quantile(v, .9)), max=float(v.max())) for k, v in dist.items()},
                  correlations=[], above_p90={})
    for dk, d in dist.items():
        for gk, g in gains.items():
            ok = ~np.isnan(g)
            samples = []
            for row in draws:
                index = np.concatenate([members[j] for j in row])
                index = index[ok[index]]
                samples.append(spearman(d[index], g[index]))
            lo, hi = np.nanpercentile(samples, [2.5, 97.5])
            result["correlations"].append(dict(distance=dk, gain=gk, n=int(ok.sum()), spearman_rho=spearman(d[ok], g[ok]),
                                               ci95_lo=float(lo), ci95_hi=float(hi)))
    threshold = np.quantile(dist["d1_deg"], .9)
    far = np.nonzero(dist["d1_deg"] > threshold)[0]
    result["above_p90"] = dict(d1_threshold_deg=float(threshold), n=len(far), cases=[
        dict(id=ids[i], d1_deg=float(dist["d1_deg"][i]), gains={k: (None if np.isnan(g[i]) else float(g[i])) for k, g in gains.items()}) for i in far],
        mean_gain_above={k: float(np.nanmean(g[far])) for k, g in gains.items()},
        mean_gain_rest={k: float(np.nanmean(np.delete(g, far))) for k, g in gains.items()})
    C.write_json(OUT / "correlations.json", result)
    with open(OUT / "gains.csv", "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "group", "d1_deg", "d5_deg", *gains])
        for i in range(len(ids)):
            writer.writerow([ids[i], groups[i], dist["d1_deg"][i], dist["d5_deg"][i], *[g[i] for g in gains.values()]])
    keys = list(gains)
    fig, axes = plt.subplots(2, (len(keys) + 1) // 2, figsize=(4.2 * ((len(keys) + 1) // 2), 7.5), squeeze=False)
    for ax, key in zip(axes.flat, keys):
        rho = next(c for c in result["correlations"] if c["distance"] == "d1_deg" and c["gain"] == key)
        ax.scatter(dist["d1_deg"], gains[key], s=14)
        ax.scatter(dist["d1_deg"][far], gains[key][far], s=14, color="C3", label="d1 > p90")
        ax.axhline(0, color="gray", lw=.6)
        ax.set_title(f"{key}\nrho={rho['spearman_rho']:.2f} [{rho['ci95_lo']:.2f}, {rho['ci95_hi']:.2f}]", fontsize=7)
        ax.set_xlabel("d1 to AMASS proxy set (deg)", fontsize=7)
        ax.set_ylabel("gain (positive = second arm better)", fontsize=7)
    axes.flat[0].legend(fontsize=6)
    for ax in axes.flat[len(keys):]:
        ax.axis("off")
    fig.suptitle("P2 exploratory: gain vs AMASS-proxy distance, 44 dev images (not an OOD detector)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "scatter.png", dpi=110)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--distances", action="store_true")
    distances() if parser.parse_args().distances else analyse()
