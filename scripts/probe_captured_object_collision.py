"""Recompile a captured object and compare static CPU/Warp contact generation.

Only the selected original object/scale is compiled. No physics step, parameter
calibration, policy action or training default is changed by this diagnostic.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    capture = args.capture
    config = json.loads((capture / "configuration.json").read_text())
    protocol = json.loads((capture / "protocol.json").read_text())
    event = json.loads((capture / "surface_peak_event.json").read_text())
    inspection = json.loads((capture / "surface_snapshot_inspection.json").read_text())
    item, world = event["object"], event["world"]
    names = inspection["GPU_contacts_against_original_CAD"][0]["collision_geoms"]
    bank = ObjectBank(
        protocol["data_root"], config, object_ids=[item["id"]], scales=[item["scale"]]
    )
    env = PaperTaskEnv(bank, evaluation=True)
    model, data = env.model, env.data
    with np.load(capture / "surface_peak_snapshot.npz") as saved:
        for key in saved.files:
            if key.startswith("model.") and not key.startswith("model.geom_"):
                field = getattr(model, key.split(".", 1)[1])
                field[:] = saved[key][world].reshape(field.shape)
        mujoco.mj_setConst(model, data)
        for name in ("qpos", "qvel", "ctrl"):
            getattr(data, name)[:] = saved["data." + name][world]
    pair = {model.geom(name).id for name in names}
    a, b = sorted(pair)
    original_flags = model.opt.disableflags
    results = {}
    for mode, flag in (("current", 0), ("no_multiccd", int(mujoco.mjtDisableBit.mjDSBL_MULTICCD))):
        model.opt.disableflags = original_flags | flag
        mujoco.mj_fwdPosition(model, data)
        row = {
            "CPU_depths_mm": [
                -float(c.dist) * 1000 for c in data.contact if set(map(int, c.geom)) == pair
            ],
            "CPU_distance_query_mm": float(mujoco.mj_geomDistance(model, data, a, b, 1.0, None))
            * 1000,
        }
        if args.cuda:
            import warp as wp

            from boya_blind_grasp.warp_backend import WarpPhysics

            physics = WarpPhysics(
                model,
                data,
                worlds=1,
                contacts_per_world=1024,
                constraints_per_world=2048,
                collision_kernel=config["simulation"].get("warp_collision_kernel", "legacy"),
            )
            physics.mw.forward(physics.model, physics.data)
            wp.synchronize()
            contact = physics.data.contact
            count = int(physics.data.nacon.numpy()[0])
            selected = np.array(
                [set(map(int, g)) == pair for g in contact.geom.numpy()[:count]], dtype=bool
            )
            row["Warp_depths_mm"] = (-1000 * contact.dist.numpy()[:count][selected]).tolist()
        results[mode] = row
    report = {
        "scope": __doc__,
        "event": event,
        "collision_geoms": names,
        "results": results,
        "physics_steps": 0,
        "source_sha256": sha256(__file__),
        "training_default_changed": False,
    }
    output = capture / "dedicated_backend_comparison.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
