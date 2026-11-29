"""Shared helpers for the Q1/Q2 probes. Depends on runtime code from the Drive code pack
(01_fastrfm/resources/runtime, 01_fastrfm/PoseDFlow), which is not on GitHub.
Run through the repo wrapper: ./hpe python <this dir>/<script>.py
"""
import hashlib
import importlib.util
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import torch

THREADS = 2
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
torch.set_num_threads(THREADS)

HERE = Path(__file__).resolve().parent
RES = HERE.parents[1]                      # 01_fastrfm/resources
RUN = RES / "results/fastrfm_one_step_dev_20261118T0435Z"
SNAP = RUN / "snapshot_20261118T071820Z/run"
CACHED = RUN / "final_snapshot_20261118T074253Z/run/seed0_benchmark_complete"
SMPL_DIR = RES / "models/smpl/SMPL_python_v.1.1.0/smpl/models"
CKPT = RES / "assets/official/checkpoints/epoch-009_step-0_loss-0.0000.ckpt"
CONFIG = RES / "assets/official/checkpoints/.hydra/config.yaml"
POSEDFLOW = RES / "runtime/PoseDFlow"
PRED_DIR = Path(os.environ.get("Q1Q2_PRED_DIR", Path.home() / "scratch/preds"))
BOOT_SEED, BOOT_N = 20261128, 10000
MAPPED = [0, 1, 3, 4, 6, 7, 15, 16, 17, 18, 19, 20]     # xy rows with a detector joint
LIMB = [3, 4, 6, 7, 17, 18, 19, 20]                      # knees, ankles, elbows, wrists (xy rows)


def frozen_driver():
    spec = importlib.util.spec_from_file_location("benchmark_original", RUN / "benchmark_original.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_cases():
    cache = torch.load(SNAP / "validation.pt", map_location="cpu", weights_only=True)
    assert cache["split"] == "validation" and len(cache["cases"]) == 44
    return cache["cases"]


def make_body():
    from scripts.fastrfm_one_step import make_body as mb
    return mb(str(SMPL_DIR), "cpu")


def load_students():
    from scripts.fastrfm_one_step import Correction
    models = {}
    for name in ("pose_only", "one_step"):
        state = torch.load(SNAP / "seed0" / f"{name}.pt", map_location="cpu", weights_only=True)
        assert state["pose_only"] == (name == "pose_only")
        model = Correction(state["pose_only"]).eval()
        model.load_state_dict(state["model"])
        models[name] = model
    return models


def make_flow(body):
    from scripts.fastrfm_posedflow import PoseDFlow
    return PoseDFlow(str(POSEDFLOW), str(CONFIG), str(CKPT), "cpu", body)


def geometric_fit_anchor(evidence, body, updates, anchor=.01):
    """Copy of scripts.fastrfm_one_step.geometric_fit with the anchor exposed.
    anchor=.01 is asserted byte-identical to the original in test_probes.py."""
    from scripts.fastrfm_one_step import correct, observations, project
    xy, confidence, _ = observations(evidence)
    valid = confidence > 0
    if not valid.any():
        return evidence
    selected = [1, 2, 4, 5, 16, 17, 18, 19]
    indices = torch.tensor(selected, device=xy.device) - 1
    params = xy.new_zeros(len(selected) * 3)
    identity = torch.eye(len(params), dtype=xy.dtype, device=xy.device)

    def transform(values):
        delta = xy.new_zeros(21, 3).index_copy(0, indices, values.reshape(-1, 3))
        return correct(evidence, delta)

    def residual(values):
        joints, _ = body(transform(values))
        return ((project(joints[1:22][valid]) - xy[valid])
                * evidence["focal"] / 25).flatten()

    def objective(values, error):
        huber = torch.nn.functional.huber_loss(error, torch.zeros_like(error), reduction="none")
        return (weights * huber).sum() + .5 * anchor * values.square().sum()

    weights = confidence[valid].repeat_interleave(2)
    for _ in range(updates):
        error = residual(params)
        jac = torch.autograd.functional.jacobian(residual, params, vectorize=True)
        if not torch.isfinite(jac).all() or not torch.isfinite(error).all():
            break
        robust = weights / error.abs().clamp_min(1)
        rhs = jac.T @ (robust * error) + anchor * params
        step = torch.linalg.solve(jac.T @ (robust[:, None] * jac) + (anchor + .01) * identity, -rhs)
        before = objective(params, error)
        for scale in (1., .5):
            proposal = params + scale * step
            if objective(proposal, residual(proposal)) < before:
                params = proposal.detach()
                break
        else:
            break
    return transform(params)


def flow_objective(flow, prediction):
    """The adapter's reprojection term (PoseDFlow._fit_body.reprojection) on a returned fit.
    Uses only the evidence fields carried in the prediction; no target."""
    with torch.no_grad():
        pixels = prediction["xy"] * prediction["focal"] + prediction["center"]
        confidence = prediction["confidence"]
        visible = prediction["mask"] & (confidence > 0)
        visible = visible.clone()
        visible[[0, 1, 11]] = False
        indices = visible.nonzero(as_tuple=True)[0]
        residual = flow._residual(prediction, indices, pixels)
        return float((confidence[indices].square() * flow.gmof(residual, sigma=100).sum(-1)).sum())


def geodesic_deg(a, b):
    cos = ((a.transpose(-1, -2) @ b).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.rad2deg(torch.acos(cos.double().clamp(-1, 1)))


def extra_metrics(prediction, joints, target, evidence):
    """Reprojection RMS (px) against the observations given to the method, and geodesic
    joint-angle error (deg) over body joints 1..21 split by observed / hidden."""
    from scripts.fastrfm_one_step import observations, project
    xy, _, visible = observations(evidence)
    out = {}
    if visible.any():
        error = (project(joints[1:22]) - xy)[visible] * evidence["focal"]
        out["reproj_rms_px"] = float(error.square().sum(-1).mean().sqrt())
    else:
        out["reproj_rms_px"] = None
    angle = geodesic_deg(prediction["rotations"][1:22], target["rotations"][1:22])
    out["angle_all_deg"] = float(angle.mean())
    out["angle_observed_deg"] = float(angle[visible].mean()) if visible.any() else None
    out["angle_hidden_deg"] = float(angle[~visible].mean()) if (~visible).any() else None
    out["n_observed"] = int(visible.sum())
    return out


def obs_rng(case_id, setting):
    """Dedicated observation-noise generator, seeded per (image id, error setting)."""
    digest = hashlib.sha256(f"obs|{case_id}|{setting}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def make_evidence(case, setting):
    """setting: 'E0' | 'E1_s{sigma}' | 'E2_p{p}'. E1/E2 are oracle-derived synthetic evidence:
    target joints 1..21 are read ONLY at rows where the cached mask is True."""
    evidence = {k: v.clone() for k, v in case["evidence"].items()}
    if setting == "E0":
        return evidence
    kind, value = setting.split("_")
    sigma, drop = (float(value[1:]), 0.) if kind == "E1" else (10., float(value[1:]))
    mask = evidence["mask"].clone()
    rows = mask.nonzero(as_tuple=True)[0]
    observed = case["target"]["joints"][1:22][rows]          # only mask=True rows are read
    rng = obs_rng(case["id"], setting)
    noise = torch.from_numpy(rng.normal(size=(21, 2))).float()   # always drawn for all rows
    uniform = torch.from_numpy(rng.uniform(size=21)).float()
    xy = torch.zeros(21, 2)
    xy[rows] = observed[:, :2] / observed[:, 2:].clamp_min(1e-4) + sigma * noise[rows] / evidence["focal"]
    if drop:
        limb = torch.zeros(21, dtype=torch.bool)
        limb[LIMB] = True
        mask = mask & ~(limb & (uniform < drop))
    xy[~mask] = 0
    evidence.update(xy=xy, mask=mask, confidence=mask.float())
    return evidence


def boot_indices(groups):
    """Sequence-level bootstrap: list of image-index arrays, fixed seed."""
    names = sorted(set(groups))
    members = [np.array([i for i, g in enumerate(groups) if g == n]) for n in names]
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, len(names), size=(BOOT_N, len(names)))
    return members, draws


def boot_ci(values, groups, stat=np.mean, _cache={}):
    """Mean (or stat) with a percentile 95% CI resampling sequences. values: per-image array
    (already a paired difference when used for comparisons). NaNs are dropped per resample."""
    values = np.asarray(values, float)
    key = tuple(groups)
    if key not in _cache:
        _cache[key] = boot_indices(groups)
    members, draws = _cache[key]
    if stat is np.mean:
        ok = ~np.isnan(values)
        sums = np.array([np.where(ok[m], values[m], 0).sum() for m in members])
        counts = np.array([ok[m].sum() for m in members])
        with np.errstate(invalid="ignore"):
            samples = sums[draws].sum(1) / counts[draws].sum(1)
    else:
        samples = np.array([stat(np.concatenate([values[members[j]] for j in row])) for row in draws])
    lo, hi = np.nanpercentile(samples, [2.5, 97.5])
    return dict(mean=float(np.nanmean(values)) if stat is np.mean else float(stat(values[~np.isnan(values)])),
                lo=float(lo), hi=float(hi))


def peak_rss_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
