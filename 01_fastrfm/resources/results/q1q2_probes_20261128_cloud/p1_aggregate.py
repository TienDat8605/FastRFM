"""P1 aggregation: per (setting, arm) means/medians with sequence-bootstrap CIs, paired differences,
Q2 slopes and plots. Reads p1_grid/rows.jsonl; cheap, safe to rerun.
usage: ./hpe python .../p1_aggregate.py
"""
import csv
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as C

OUT = C.HERE / "p1_grid"
METRICS = ["pa_mpjpe", "mpjpe", "pa_mpvpe", "low_confidence_mpjpe", "reproj_rms_px",
           "angle_all_deg", "angle_observed_deg", "angle_hidden_deg"]
ORDER = ["E0", "E1_s0", "E1_s5", "E1_s10", "E1_s20", "E2_p0.3", "E2_p0.6"]
B, C_ARM, C2 = "b_geom3_anchor0.01", "c_pose_only", "c_one_step"


def main():
    rows = [json.loads(line) for line in open(OUT / "rows.jsonl")]
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / "rows.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    table = defaultdict(dict)                       # (setting, arm) -> id -> row
    for r in rows:
        table[r["setting"], r["arm"]][r["id"]] = r
    settings = [s for s in ORDER if any(k[0] == s for k in table)]
    ids = {s: sorted(table[s, "a_passthrough"]) for s in settings}
    group = {r["id"]: r["group"] for r in rows}

    def column(setting, arm, key):
        return np.array([np.nan if table[setting, arm][i].get(key) is None else table[setting, arm][i][key] for i in ids[setting]], float)

    def largest(setting):
        """Pre-registered primary (d): the largest budget that was run on EVERY error setting."""
        return next(a for a in ("d_rfm_100x20", "d_rfm_100x4", "d_rfm_50x2", "d_rfm_20x2") if all((s, a) in table for s in settings))

    aggregates = []
    for setting in settings:
        groups = [group[i] for i in ids[setting]]
        for arm in dict.fromkeys(k[1] for k in table if k[0] == setting):
            seconds = column(setting, arm, "seconds")
            out = dict(setting=setting, arm=arm, n_images=len(groups), n_sequences=len(set(groups)),
                       median_seconds=float(np.median(seconds)), p90_seconds=float(np.quantile(seconds, .9)),
                       median_prep_seconds=float(np.median(column(setting, arm, "prep_seconds"))),
                       median_fit_seconds=float(np.median(column(setting, arm, "fit_seconds"))),
                       median_decode_fk_mesh_seconds=float(np.median(column(setting, arm, "decode_seconds"))))
            for key in METRICS:
                values = column(setting, arm, key)
                if np.isnan(values).all():
                    out.update({f"{key}_mean": None, f"{key}_ci_lo": None, f"{key}_ci_hi": None, f"{key}_median": None, f"{key}_n": 0})
                    continue
                ci = C.boot_ci(values, groups)
                out.update({f"{key}_mean": ci["mean"], f"{key}_ci_lo": ci["lo"], f"{key}_ci_hi": ci["hi"],
                            f"{key}_median": float(np.nanmedian(values)), f"{key}_n": int((~np.isnan(values)).sum())})
            aggregates.append(out)
    with open(OUT / "aggregates.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(aggregates[0]))
        writer.writeheader()
        writer.writerows(aggregates)
    agg = {(a["setting"], a["arm"]): a for a in aggregates}

    paired = []
    for setting in settings:
        groups = [group[i] for i in ids[setting]]
        big = largest(setting)
        comparisons = [("(d)-(b) primary", big, B), ("(d)-(c) primary", big, C_ARM), ("(c)-(b) primary", C_ARM, B)]
        for d in ("d_rfm_20x2", "d_rfm_50x2", "d_rfm_100x4", "d_rfm_100x20"):
            if (setting, d) in table and d != big:
                comparisons += [("(d)-(b) other budget", d, B), ("(d)-(c) other budget", d, C_ARM)]
        comparisons += [("(d)-(c) one_step", big, C2), ("(c)-(b) one_step", C2, B), ("(d)-(a)", big, "a_passthrough"),
                        ("(c)-(a)", C_ARM, "a_passthrough"), ("(b)-(a)", B, "a_passthrough")]
        for anchor in ("0.1", "1"):
            comparisons.append(("(d)-(b) anchor ladder", big, f"b_geom3_anchor{anchor}"))
        for budget in ("20x2", "50x2"):
            e = next((a for (s, a) in table if s == setting and a.startswith(f"e_rfm_{budget}_K")), None)
            if e:
                comparisons.append(("(e)-(d) matched budget", e, f"d_rfm_{budget}"))
                oracle = next(a for (s, a) in table if s == setting and a.startswith(f"ORACLE_UPPER_BOUND_rfm_{budget}_K"))
                comparisons.append(("ORACLE UPPER BOUND - (d), not a method", oracle, f"d_rfm_{budget}"))
        for label, first, second in comparisons:
            for key in ("pa_mpjpe", "angle_all_deg", "mpjpe", "pa_mpvpe", "angle_hidden_deg", "angle_observed_deg", "low_confidence_mpjpe"):
                diff = column(setting, first, key) - column(setting, second, key)
                if np.isnan(diff).all():
                    continue
                ci = C.boot_ci(diff, groups)
                reading = "CI includes 0" if ci["lo"] <= 0 <= ci["hi"] else ("favours first" if ci["hi"] < 0 else "favours second")
                paired.append(dict(setting=setting, comparison=label, first=first, second=second, metric=key,
                                   n_images=int((~np.isnan(diff)).sum()), mean_diff=ci["mean"], ci_lo=ci["lo"], ci_hi=ci["hi"],
                                   median_diff=float(np.nanmedian(diff)), reading=reading))
    with open(OUT / "paired_differences.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)

    def pick(setting, label, metric):
        return next((p for p in paired if p["setting"] == setting and p["comparison"] == label and p["metric"] == metric), None)

    # pre-registered checks
    sigma_settings = [s for s in ("E1_s0", "E1_s5", "E1_s10", "E1_s20") if s in settings]
    drop_settings = [s for s in ("E1_s10", "E2_p0.3", "E2_p0.6") if s in settings]
    checks = {}
    for metric in ("pa_mpjpe", "angle_all_deg"):
        q1 = {}
        for label in ("(d)-(b) primary", "(d)-(c) primary"):
            q1[label] = {s: pick(s, label, metric)["reading"] for s in ["E0"] + sigma_settings}
        d_wins_somewhere = any(v == "favours first" for label in q1.values() for v in label.values())
        trend = {}
        for name, chain in (("sigma", sigma_settings), ("dropout", drop_settings)):
            diffs = [pick(s, "(d)-(b) primary", metric)["mean_diff"] for s in chain]
            weakest = pick(chain[-1], "(d)-(b) primary", metric)
            trend[name] = dict(settings=chain, mean_diff=diffs,
                               advantage_grows_monotonically=bool(all(b < a for a, b in zip(diffs, diffs[1:]))),
                               weakest_setting_ci=[weakest["ci_lo"], weakest["ci_hi"]],
                               weakest_setting_favours_d=bool(weakest["ci_hi"] < 0))
        checks[metric] = dict(q1_readings=q1, q1_unsupported_by_preregistered_rule=not d_wins_somewhere, trend=trend,
                              prior_helps_when_evidence_weak_supported=bool(any(
                                  t["advantage_grows_monotonically"] and t["weakest_setting_favours_d"] for t in trend.values())))

    # Q2 descriptive slopes (PA-MPJPE)
    slopes = dict(note="descriptive, dev set only; negative = error falls", evidence_mm_per_px={}, prior_compute_mm_per_second={}, hypotheses_mm_per_second={})
    sig = np.array([float(s.split("_s")[1]) for s in sigma_settings])
    for arm in ("a_passthrough", B, C_ARM, C2, "d_rfm_20x2", "d_rfm_50x2", "d_rfm_100x4"):
        means = np.array([agg[s, arm]["pa_mpjpe_mean"] for s in sigma_settings])
        slopes["evidence_mm_per_px"][arm] = dict(sigma_px=sig.tolist(), pa_mpjpe=means.tolist(), least_squares_slope=float(np.polyfit(sig, means, 1)[0]),
                                                 e0_minus_oracle_sigma0_mm=float(agg["E0", arm]["pa_mpjpe_mean"] - means[0]))
    budgets = [a for a in ("d_rfm_20x2", "d_rfm_50x2", "d_rfm_100x4", "d_rfm_100x20") if ("E0", a) in agg]
    for setting in settings:
        chain = [a for a in budgets if (setting, a) in agg]
        slopes["prior_compute_mm_per_second"][setting] = [
            dict(frm=a, to=b, d_pa_mpjpe=agg[setting, b]["pa_mpjpe_mean"] - agg[setting, a]["pa_mpjpe_mean"],
                 d_median_seconds=agg[setting, b]["median_seconds"] - agg[setting, a]["median_seconds"],
                 slope=(agg[setting, b]["pa_mpjpe_mean"] - agg[setting, a]["pa_mpjpe_mean"]) / (agg[setting, b]["median_seconds"] - agg[setting, a]["median_seconds"]))
            for a, b in zip(chain, chain[1:])]
        slopes["hypotheses_mm_per_second"][setting] = []
        for budget in ("20x2", "50x2"):
            e = next((a for (s, a) in agg if s == setting and a.startswith(f"e_rfm_{budget}_K")), None)
            if e:
                d = f"d_rfm_{budget}"
                dt = agg[setting, e]["median_seconds"] - agg[setting, d]["median_seconds"]
                slopes["hypotheses_mm_per_second"][setting].append(dict(
                    frm=d, to=e, d_pa_mpjpe=agg[setting, e]["pa_mpjpe_mean"] - agg[setting, d]["pa_mpjpe_mean"], d_median_seconds=dt,
                    slope=(agg[setting, e]["pa_mpjpe_mean"] - agg[setting, d]["pa_mpjpe_mean"]) / dt))
    C.write_json(OUT / "summary.json", dict(settings=settings, n_images={s: len(ids[s]) for s in settings},
                                            primary_d_arm={s: largest(s) for s in settings}, preregistered_checks=checks, q2_slopes=slopes,
                                            bootstrap=dict(unit="sequence", resamples=C.BOOT_N, seed=C.BOOT_SEED, ci="percentile 95%")))

    # plots
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for a in aggregates:
        if a["setting"] != "E0" or a["arm"].startswith("seed"):
            continue
        oracle = a["arm"].startswith("ORACLE")
        ax.errorbar(max(a["median_seconds"], 1e-3), a["pa_mpjpe_mean"],
                    yerr=[[a["pa_mpjpe_mean"] - a["pa_mpjpe_ci_lo"]], [a["pa_mpjpe_ci_hi"] - a["pa_mpjpe_mean"]]],
                    fmt="x" if oracle else "o", color="gray" if oracle else None, capsize=2)
        ax.annotate(a["arm"].replace("ORACLE_UPPER_BOUND", "ORACLE UB"), (max(a["median_seconds"], 1e-3), a["pa_mpjpe_mean"]), fontsize=6,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("median inclusive CPU seconds per image (2 threads; cached evidence -> mesh)")
    ax.set_ylabel("PA-MPJPE mm (mean, 95% sequence-bootstrap CI)")
    ax.set_title("E0 (real cached detector keypoints), 44 dev images, development only")
    fig.tight_layout()
    fig.savefig(OUT / "quality_vs_cpu_time_E0.png", dpi=120)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    arms = ["a_passthrough", B, "b_geom3_anchor1", C_ARM, "d_rfm_20x2", "d_rfm_100x4"] + [a for a in ("e_rfm_50x2_K4_select", "e_rfm_50x2_K2_select") if ("E0", a) in agg]
    for ax, key, label in ((axes[0], "pa_mpjpe", "PA-MPJPE mm"), (axes[1], "angle_all_deg", "joint-angle error deg")):
        for arm in arms:
            present = [s for s in settings if (s, arm) in agg]
            ax.errorbar(range(len(present)), [agg[s, arm][f"{key}_mean"] for s in present],
                        yerr=[[agg[s, arm][f"{key}_mean"] - agg[s, arm][f"{key}_ci_lo"] for s in present],
                              [agg[s, arm][f"{key}_ci_hi"] - agg[s, arm][f"{key}_mean"] for s in present]], marker="o", ms=3, capsize=2, label=arm, lw=1)
        ax.set_xticks(range(len(settings)), settings, fontsize=7)
        ax.set_ylabel(label)
    axes[0].legend(fontsize=6)
    fig.suptitle("P1: arms x keypoint error setting (E1/E2 = oracle-derived synthetic evidence), development only", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "arms_by_setting.png", dpi=120)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key in zip(axes, ("pa_mpjpe", "angle_all_deg")):
        for offset, label in enumerate(("(d)-(b) primary", "(d)-(c) primary", "(c)-(b) primary")):
            items = [pick(s, label, key) for s in settings]
            ax.errorbar(np.arange(len(settings)) + .15 * (offset - 1), [p["mean_diff"] for p in items],
                        yerr=[[p["mean_diff"] - p["ci_lo"] for p in items], [p["ci_hi"] - p["mean_diff"] for p in items]],
                        fmt="o", capsize=2, label=label)
        ax.axhline(0, color="gray", lw=.7)
        ax.set_xticks(range(len(settings)), settings, fontsize=7)
        ax.set_ylabel(f"paired difference in {key} (negative favours first arm)", fontsize=7)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "paired_differences.png", dpi=120)
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
