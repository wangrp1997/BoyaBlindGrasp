"""Run production contact predicates on the exact saved GPU contact buffers."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
import warp as wp

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.device_contacts import DeviceContacts
from boya_blind_grasp.diagnostics import TaskSnapshot
from boya_blind_grasp.surfaces import InnerSurfaces
from boya_blind_grasp.task import ObjectBank
from boya_blind_grasp.warp_task import WarpTask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    snapshot_path = args.capture / "surface_peak_snapshot.npz"
    snapshot = TaskSnapshot.load(snapshot_path, "cuda:0")
    config = snapshot.metadata["configuration"]
    protocol = json.loads((args.capture / "protocol.json").read_text())
    event = json.loads((args.capture / "surface_peak_event.json").read_text())
    bank = ObjectBank(protocol["data_root"], config)
    env = WarpTask(bank, worlds=snapshot.metadata["worlds"],
                   evaluation=snapshot.metadata["evaluation"], capture_physics=False)
    snapshot.restore(env)
    saved_inner = wp.to_torch(env.contacts.inner).clone()
    before = {name: getattr(env, name).clone() for name in ("qpos", "qvel", "ctrl")}
    rng = env.generator.get_state().clone()
    any_old, inner_old = env.contacts.update()
    old_any, old_inner = any_old.clone(), inner_old.clone()
    torch.testing.assert_close(old_inner, saved_inner, rtol=0, atol=0)
    surfaces = InnerSurfaces(env.reference.model, env.reference.data, env.index,
                             env.task["surface_tolerance"], env.task["surface_normal_cosine"],
                             "dual_surface_witness_v1")
    candidate = DeviceContacts(env.physics, surfaces, env.index,
                                object_meshes=[v.mesh_id for v in bank.variants])
    any_new, inner_new = candidate.update()
    torch.testing.assert_close(any_new, old_any, rtol=0, atol=0)
    for name, value in before.items():
        torch.testing.assert_close(getattr(env, name), value, rtol=0, atol=0)
    assert torch.equal(rng, env.generator.get_state())
    world = event["world"]
    model, data = env.snapshot(world)
    model.geom_sameframe[list(bank.object_geoms)] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
    mujoco.mj_fwdPosition(model, data)
    c, d = env.physics.data.contact, env.physics.data
    n = int(wp.to_torch(d.nacon)[0])
    chosen = np.flatnonzero(c.worldid.numpy()[:n] == world)
    raw = {name: getattr(c, name).numpy()[chosen] for name in ("geom", "dist", "pos", "frame")}
    data.ncon = 0
    for i in range(len(chosen)):
        contact = mujoco.MjContact()
        contact.geom = raw["geom"][i]
        contact.geom1, contact.geom2 = raw["geom"][i]
        contact.dist, contact.pos = raw["dist"][i], raw["pos"][i]
        contact.frame = raw["frame"][i].ravel()
        assert mujoco.mj_addContact(model, data, contact) == 0
    _, cpu_old = env.reference.surfaces.contacts(model, data, env.index)
    _, cpu_new = surfaces.contacts(model, data, env.index)
    np.testing.assert_array_equal(cpu_old, old_inner[world].cpu().numpy())
    np.testing.assert_array_equal(cpu_new, inner_new[world].cpu().numpy())
    coverage_old = (old_inner * env.link_weights).sum(-1)
    coverage_new = (inner_new * env.link_weights).sum(-1)
    assert float(coverage_old[world]) == 1.0
    assert float(coverage_new[world]) == 0.0
    old, new = old_inner.cpu().numpy() > 0, inner_new.cpu().numpy() > 0
    report = {
        "scope": __doc__, "source_capture": str(args.capture), "worlds": env.worlds,
        "variants": len(bank.variants), "legacy_flags_reproduced_exactly": True,
        "same_original_GPU_contacts": True, "teacher_any_contact_identical": True,
        "physical_state_and_task_rng_unchanged": True,
        "accepted_link_samples_old": int(old.sum()), "accepted_link_samples_new": int(new.sum()),
        "removed_links": int((old & ~new).sum()), "added_links": int((~old & new).sum()),
        "target_event": event,
        "target_GPU_coverage_old": float(coverage_old[world]),
        "target_GPU_coverage_new": float(coverage_new[world]),
        "target_CPU_coverage_old": float(cpu_old @ bank.link_weights),
        "target_CPU_coverage_new": float(cpu_new @ bank.link_weights),
        "snapshot_sha256": sha256(snapshot_path), "script_sha256": sha256(Path(__file__)),
        "limitations": [
            "One full-batch frozen snapshot, not a new dynamics trajectory or training result.",
            "Filtering coverage cannot alter physical penetration or mimic response.",
            "No new penetration-depth cutoff is introduced; existing CAD tolerance/normal apply."],
    }
    np.savez_compressed(args.output / "flags.npz", legacy=old, dual=new,
                        variant=env.variant_index.cpu().numpy())
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
