"""Compare midpoint and reconstructed hand-surface tests at saved GPU poses.

This is a read-only geometry probe, not a replay of original dynamics/rewards.
It changes neither the task's coverage rule nor its contact/servo parameters.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
import warp as wp

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.reward_audit import BoundaryRewardAudit, audit_contacts
from boya_blind_grasp.task import ObjectBank
from boya_blind_grasp.warp_task import WarpTask


def validate_sphere_witness():
    results = []
    for separation in (0.039, 0.030, 0.015):
        model = mujoco.MjModel.from_xml_string(f"""<mujoco><worldbody>
          <geom type="sphere" size="0.02"/>
          <body pos="{separation} 0 0"><freejoint/><geom type="sphere" size="0.02"/></body>
          </worldbody></mujoco>""")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        assert data.ncon == 1
        contact = data.contact[0]
        first = contact.pos - 0.5 * contact.dist * contact.frame[:3]
        second = contact.pos + 0.5 * contact.dist * contact.frame[:3]
        errors = [abs(np.linalg.norm(point - data.geom_xpos[geom]) - 0.02)
                  for point, geom in ((first, contact.geom1), (second, contact.geom2))]
        assert max(errors) < 1e-10
        results.append({"depth_mm": -float(contact.dist) * 1000,
                        "surface_radius_errors_m": errors})
    return results


def classify(env, positions, audit):
    p, original = env.physics, env.contacts
    d, c, m = p.data, p.data.contact, p.model
    for array in (audit.depth, audit.count, audit.accepted_depth, audit.accepted_count):
        array.zero_()
    audit.accepted_min_depth.fill_(float("inf"))
    wp.launch(audit_contacts, dim=c.dist.shape[0], device=p.device,
              inputs=[d.nacon, c.worldid, c.dist, c.geom, positions, c.frame,
                      m.geom_bodyid, original.body_link, d.xpos, d.xmat,
                      original.mesh_ids, original.axes, env.index.object_body,
                      env.reference.model.geom("table").id,
                      original.surfaces.tolerance, original.surfaces.normal_cosine,
                      audit.depth, audit.count, audit.accepted_depth,
                      audit.accepted_min_depth, audit.accepted_count])
    return {"inner": (audit.accepted_count.numpy() > 0),
            "accepted_depth_m": audit.accepted_depth.numpy(),
            "accepted_min_depth_m": np.where(audit.accepted_count.numpy() > 0,
                                              audit.accepted_min_depth.numpy(), 0)}


def hand_surface_positions(env):
    """Recover the hand-side witness from MuJoCo's midpoint, signed dist and normal."""
    c = env.physics.data.contact
    geoms = wp.to_torch(c.geom).long()
    body = wp.to_torch(env.physics.model.geom_bodyid)[geoms.clamp_min(0)].long()
    links = wp.to_torch(env.contacts.body_link)[body]
    hand_first = (links[:, 0] >= 0) & (body[:, 1] == env.index.object_body)
    hand_second = (links[:, 1] >= 0) & (body[:, 0] == env.index.object_body)
    active = torch.arange(len(geoms), device=env.device) < wp.to_torch(
        env.physics.data.nacon
    )[0]
    active &= (geoms >= 0).all(-1) & (hand_first | hand_second)
    sign = torch.where(hand_first, 1.0, -1.0)
    points = wp.to_torch(c.pos).clone()
    offset = (-0.5 * wp.to_torch(c.dist) * sign)[:, None] * wp.to_torch(c.frame)[:, 0]
    points.add_(torch.where(active[:, None], offset, 0.0))
    return points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads((args.capture / "configuration.json").read_text())
    protocol = json.loads((args.capture / "protocol.json").read_text())
    capture = json.loads((args.capture / "demo_capture.json").read_text())
    selected = capture["selected_worlds"]
    bank = ObjectBank(protocol["data_root"], config,
                      object_ids=[r["object_id"] for r in selected], scales=[1.0])
    env = WarpTask(bank, worlds=len(selected), evaluation=True, capture_physics=False)
    choices = [next(i for i, v in enumerate(bank.variants) if v.object_id == r["object_id"])
               for r in selected]
    env.reset(variant=choices, randomize=False)
    audit = BoundaryRewardAudit(env)
    states = [np.load(args.capture / f"world_{r['world']}_motion.npz") for r in selected]
    stride = config["task"]["policy_steps"]
    length = min(len(z["qpos"]) // stride for z in states)
    original = np.load(args.capture / "reward_contact_boundaries.npz")
    rows = []
    for step in range(length):
        frame = (step + 1) * stride - 1
        env.qpos.copy_(env.tensor(np.stack([z["qpos"][frame] for z in states])))
        env.qvel.copy_(env.tensor(np.stack([z["qvel"][frame] for z in states])))
        env.physics.mw.forward(env.physics.model, env.physics.data)
        env.contacts.update()
        midpoint = classify(env, env.physics.data.contact.pos, audit)
        np.testing.assert_array_equal(midpoint["inner"], env.contacts.inner.numpy() > 0)
        points = hand_surface_positions(env)
        surface = classify(env, wp.from_torch(points, dtype=wp.vec3), audit)
        saved = original["inner"][step, [r["world"] for r in selected]] > 0
        rows.append({"midpoint_inner": midpoint["inner"], "surface_inner": surface["inner"],
                     "midpoint_depth_m": midpoint["accepted_depth_m"],
                     "surface_depth_m": surface["accepted_depth_m"],
                     "saved_original_inner": saved})
    arrays = {name: np.stack([r[name] for r in rows]) for name in rows[0]}
    np.savez_compressed(args.output / "surface_probe.npz", **arrays)
    report = {"kind": __doc__, "capture": str(args.capture),
              "sphere_reference": validate_sphere_witness(),
              "worlds": selected, "policy_boundaries_per_world": length,
              "original_saved_flag_mismatches": int(np.count_nonzero(
                  arrays["saved_original_inner"] != arrays["midpoint_inner"])),
              "accepted_link_samples_midpoint": int(arrays["midpoint_inner"].sum()),
              "accepted_link_samples_surface": int(arrays["surface_inner"].sum()),
              "removed_link_samples": int((arrays["midpoint_inner"]
                                           & ~arrays["surface_inner"]).sum()),
              "added_link_samples": int((~arrays["midpoint_inner"]
                                         & arrays["surface_inner"]).sum()),
              "max_accepted_depth_mm_midpoint": float(arrays["midpoint_depth_m"].max() * 1000),
              "max_accepted_depth_mm_surface": float(arrays["surface_depth_m"].max() * 1000),
              "per_world": [], "script_sha256": sha256(Path(__file__)),
              "limitations": [
                  "Only four previously selected worlds; the deepest full-batch worlds lack qpos.",
                  "GPU forward at saved poses does not replay original dynamics or solved forces.",
                  "A corrected surface-location test cannot eliminate physically deep contacts.",
                  "No production coverage, servo or physics setting was changed."]}
    for index, selected_world in enumerate(selected):
        report["per_world"].append({**selected_world,
            "midpoint_link_samples": int(arrays["midpoint_inner"][:, index].sum()),
            "surface_link_samples": int(arrays["surface_inner"][:, index].sum()),
            "removed": int((arrays["midpoint_inner"][:, index]
                            & ~arrays["surface_inner"][:, index]).sum()),
            "added": int((~arrays["midpoint_inner"][:, index]
                          & arrays["surface_inner"][:, index]).sum())})
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
