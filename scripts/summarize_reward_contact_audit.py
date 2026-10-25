"""Summarize actual GPU reward-boundary contacts; depth bins are descriptive."""

import argparse
import json
from pathlib import Path

import numpy as np

from boya_blind_grasp.datasets import sha256


def summarize(capture):
    config = json.loads((capture / "configuration.json").read_text())
    assets = json.loads((capture / "assets.json").read_text())
    demo = json.loads((capture / "demo_capture.json").read_text())
    source = capture / "reward_contact_boundaries.npz"
    with np.load(source) as saved:
        arrays = {key: saved[key] for key in saved.files}
    inner = arrays["inner"] > 0
    accepted = arrays["accepted_count"] > 0
    np.testing.assert_array_equal(inner, accepted)
    np.testing.assert_allclose(arrays["reward_terms"].sum(-1), arrays["reward"],
                               rtol=2e-6, atol=2e-7)
    depth, accepted_depth = arrays["depth_m"], arrays["accepted_depth_m"]
    link_reward = (arrays["reward_dt"][..., None] * arrays["link_weights"]
                   * config["task"]["coverage_weight"])
    total_coverage_reward = float(arrays["reward_terms"][..., 0].sum(dtype=np.float64))
    report = {
        "scope": __doc__, "capture": str(capture),
        "coverage_contact_mode": config["task"].get("coverage_contact_mode", "hand_midpoint_v1"),
        "training_progress": demo["training_progress"],
        "policy_boundaries": int(depth.shape[0]), "worlds": int(depth.shape[1]),
        "world_boundary_samples": int(np.prod(depth.shape[:2])),
        "accepted_flags_match_original": True,
        "reward_sum_error_max": float(arrays["reward_reconstruction_error"].max()),
        "reward_terms_sum": dict(zip(arrays["reward_term_names"].tolist(),
                                     arrays["reward_terms"].sum(axis=(0, 1),
                                                                 dtype=np.float64).tolist())),
        "positive_coverage_samples": int((arrays["coverage"] > 0).sum()),
        "accepted_hand_object_depth_max_mm": float(accepted_depth.max() * 1000),
        "categories": {}, "accepted_depth_bins": {}, "deepest_accepted_events": [],
        "limitations": [
            "Contacts are original GPU post-forward contacts at the exact reward boundary; "
            "not substep maxima or solved constraint forces.",
            "Depth is penetration of collision geometry, not necessarily original CAD surfaces.",
            "A link scores once regardless of the number or depth of accepted contacts.",
            "Only-deep counts describe removing such contacts at the same fixed pose; "
            "no reward or physics rule was changed.",
            "Co-occurrence with table/self contact is not direct attribution to that contact.",
            "Four PPO updates cannot establish learned exploitation or convergence.",
        ],
        "source_sha256": sha256(source), "summary_script_sha256": sha256(Path(__file__)),
    }
    for category, name in enumerate(arrays["contact_categories"]):
        values = depth[..., category]
        report["categories"][str(name)] = {
            "max_depth_mm": float(values.max() * 1000),
            "contact_samples": int((arrays["contact_count"][..., category] > 0).sum()),
            "depth_bins_mm": {},
        }
        for mm in (1, 2, 5, 10):
            mask = values > mm / 1000
            report["categories"][str(name)]["depth_bins_mm"][str(mm)] = {
                "samples": int(mask.sum()),
                "worlds": int(mask.any(axis=0).sum()),
                "positive_coverage_samples": int((mask & (arrays["coverage"] > 0)).sum()),
                "positive_height_samples": int((mask & (arrays["height"] > 0)).sum()),
                "positive_hold_samples": int((mask & (arrays["hold"] > 0)).sum()),
            }
    for mm in (1, 2, 5, 10):
        any_deep = accepted & (accepted_depth > mm / 1000)
        only_deep = accepted & (arrays["accepted_min_depth_m"] > mm / 1000)
        reward = float(np.where(only_deep, link_reward, 0).sum(dtype=np.float64))
        report["accepted_depth_bins"][str(mm)] = {
            "accepted_links_with_any_deep_contact": int(any_deep.sum()),
            "accepted_links_with_only_deep_contacts": int(only_deep.sum()),
            "world_boundary_samples_with_any_deep_accepted_contact": int(any_deep.any(-1).sum()),
            "worlds_with_any_deep_accepted_contact": int(any_deep.any(axis=(0, 2)).sum()),
            "coverage_reward_from_links_with_only_deep_contacts": reward,
            "fraction_of_total_coverage_reward": reward / max(total_coverage_reward, 1e-30),
        }
    # One event per world/boundary, rather than repeatedly showing its different links.
    peaks = accepted_depth.max(-1)
    flat = np.argsort(peaks.ravel())[-12:][::-1]
    for index in flat:
        step, world = np.unravel_index(index, peaks.shape)
        link = int(accepted_depth[step, world].argmax())
        variant = int(arrays["variant"][step, world])
        report["deepest_accepted_events"].append({
            "policy_boundary": int(step), "world": int(world),
            "elapsed_s": float(arrays["elapsed"][step, world]),
            "variant": variant, "object": assets["objects"][variant], "link_index": link,
            "accepted_max_depth_mm": float(accepted_depth[step, world, link] * 1000),
            "accepted_min_depth_mm": float(arrays["accepted_min_depth_m"][step, world, link]
                                           * 1000),
            "accepted_contact_count_on_link": int(arrays["accepted_count"][step, world, link]),
            "depths_mm": (depth[step, world] * 1000).tolist(),
            "reward": float(arrays["reward"][step, world]),
            "reward_terms": arrays["reward_terms"][step, world].tolist(),
            "coverage": float(arrays["coverage"][step, world]),
            "success": bool(arrays["success"][step, world]),
        })
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.capture)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
