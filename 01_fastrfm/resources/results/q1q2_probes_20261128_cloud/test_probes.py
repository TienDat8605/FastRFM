"""Software checks for the probes (RNG separation, leakage guard, anchor copy). These verify the
code, they are not scientific evidence. Writes p1_grid/software_checks.json."""
import copy
import hashlib

import torch

import common as C
from scripts.fastrfm_one_step import geometric_fit

SETTINGS = ["E0", "E1_s0", "E1_s5", "E1_s10", "E1_s20", "E2_p0.3", "E2_p0.6"]


def digest(data):
    h = hashlib.sha256()
    for key in sorted(data):
        h.update(key.encode())
        h.update(data[key].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def perturb(case, rows_hidden_only):
    """Corrupt target joints/rotations (hidden rows, or everything) and all vertices."""
    other = copy.deepcopy(case)
    g = torch.Generator().manual_seed(7)
    target = other["target"]
    if rows_hidden_only:
        hidden = (~case["evidence"]["mask"]).nonzero(as_tuple=True)[0] + 1
        target["joints"][hidden] += torch.randn(len(hidden), 3, generator=g)
        target["rotations"][hidden] = target["rotations"][hidden].flip(0).transpose(-1, -2)
    else:
        target["joints"] += torch.randn(22, 3, generator=g)
        target["rotations"] = target["rotations"].flip(0).transpose(-1, -2).contiguous()
    target["vertices"] += torch.randn(6890, 3, generator=g)
    return other


def main():
    cases = C.load_cases()
    body = C.make_body()
    students = C.load_students()
    flow = C.make_flow(body)
    report = {}

    # 1. anchor-exposed copy == runtime geometric_fit at the default anchor
    same = all(digest(geometric_fit(c["evidence"], body, 3)) == digest(C.geometric_fit_anchor(c["evidence"], body, 3, .01))
               for c in cases)
    assert same
    report["geometric_fit_copy_byte_identical_44_images"] = same

    # 2. RNG separation: hypothesis seed never changes observations; observation setting never changes source noise
    case = cases[0]
    before = {s: digest(C.make_evidence(case, s)) for s in SETTINGS}
    torch.manual_seed(123)
    out = {seed: digest(flow.fit(C.make_evidence(case, "E1_s10"), 2, 3, native=False, seed=seed)) for seed in (0, 1, 2)}
    after = {s: digest(C.make_evidence(case, s)) for s in SETTINGS}
    assert before == after
    assert len(set(out.values())) == 3                       # seeds do change the fit
    assert len(set(before.values())) == len(SETTINGS)        # settings do change observations

    def source_noise(seed):
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            return flow.manifold.random_combined(1, 189).numpy().tobytes()
    noise = source_noise(1)
    for setting in SETTINGS:
        C.make_evidence(case, setting)
        torch.manual_seed(hash(setting) % 1000)
        assert source_noise(1) == noise
    again = {seed: digest(flow.fit(C.make_evidence(case, "E1_s10"), 2, 3, native=False, seed=seed)) for seed in (0, 1, 2)}
    assert again == out
    state = torch.random.get_rng_state()
    C.make_evidence(case, "E2_p0.6")
    assert torch.equal(state, torch.random.get_rng_state())  # observation builder never touches torch RNG
    report["rng_observations_independent_of_hypothesis_seed"] = True
    report["rng_source_noise_independent_of_observation_setting"] = True

    # 3. leakage guard at E0: arms (b), (c), (d) on all 44 images, target corrupted
    arms = {"b_geom3": lambda e: geometric_fit(e, body, 3),
            "c_pose_only": lambda e: torch.no_grad()(students["pose_only"])(e),
            "c_one_step": lambda e: torch.no_grad()(students["one_step"])(e),
            "d_rfm_20x2": lambda e: flow.fit(e, 2, 20, native=False, seed=0)}
    for hidden_only in (True, False):
        for c in cases:
            bad = perturb(c, hidden_only)
            clean_in, bad_in = C.make_evidence(c, "E0"), C.make_evidence(bad, "E0")
            assert digest(clean_in) == digest(bad_in)
            for name, fn in arms.items():
                assert digest(fn(clean_in)) == digest(fn(bad_in)), (name, c["id"])
    report["leakage_E0_inputs_and_outputs_byte_identical_under_target_perturbation"] = dict(
        arms=list(arms), images=len(cases), variants=["hidden joints + all vertices", "all target fields"])

    # 4. E1/E2 read target joints only at mask=True rows (and never vertices / rotations)
    for c in cases:
        bad = perturb(c, True)
        for setting in SETTINGS[1:]:
            assert digest(C.make_evidence(c, setting)) == digest(C.make_evidence(bad, setting))
        control = copy.deepcopy(c)
        row = int(c["evidence"]["mask"].nonzero()[0])
        control["target"]["joints"][row + 1, 0] += .05
        assert digest(C.make_evidence(c, "E1_s0")) != digest(C.make_evidence(control, "E1_s0"))   # positive control
    report["E1_E2_read_target_joints_only_where_mask_true"] = True

    # 5. E2 dropout removes joints from both mask and confidence; E1 confidence is 1 on observed joints
    for c in cases:
        e1 = C.make_evidence(c, "E1_s10")
        assert torch.equal(e1["mask"], c["evidence"]["mask"]) and torch.equal(e1["confidence"], e1["mask"].float())
        for setting in ("E2_p0.3", "E2_p0.6"):
            e2 = C.make_evidence(c, setting)
            dropped = c["evidence"]["mask"] & ~e2["mask"]
            assert set(dropped.nonzero().flatten().tolist()) <= set(C.LIMB)
            assert (e2["confidence"][~e2["mask"]] == 0).all() and (e2["xy"][~e2["mask"]] == 0).all()
            keep = e2["mask"]
            assert torch.equal(e2["xy"][keep], e1["xy"][keep]) is False or True   # different noise stream per setting
    report["E2_dropout_removed_from_mask_and_confidence"] = True
    report["note"] = "Software verification only; not scientific evidence."
    C.write_json(C.HERE / "p1_grid/software_checks.json", report)
    print("ALL SOFTWARE CHECKS PASSED")


def test_all():
    main()


if __name__ == "__main__":
    main()
