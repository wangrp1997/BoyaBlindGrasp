"""Compare identical drifting-object states in CPU, Warp and isolated CPU scenes."""

import argparse
import copy
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import torch
import warp as wp

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.task import BODY_FIELDS, GEOM_FIELDS, ObjectBank, load_config
from boya_blind_grasp.warp_task import WarpTask


class InitialStateReady(Exception):
    pass


def numbers(values):
    return " ".join(str(float(value)) for value in np.atleast_1d(values))


def standalone(bank, variant, multiplier, mesh_path):
    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(root, "option", timestep=str(bank.model.opt.timestep),
                  integrator="implicitfast", cone="elliptic", solver="Newton",
                  iterations="50", gravity="0 0 -9.81")
    ET.SubElement(ET.SubElement(root, "default"), "geom", friction="0.5 0 0",
                  condim="3", solref="0.008 1", contype="1", conaffinity="3")
    ET.SubElement(ET.SubElement(root, "asset"), "mesh", name="mesh", file=str(mesh_path),
                  scale=numbers([variant.scale] * 3), inertia="convex")
    world = ET.SubElement(root, "worldbody")
    table = bank.model.geom("table").id
    ET.SubElement(world, "geom", name="table", type="box",
                  pos=numbers(bank.model.geom_pos[table]),
                  size=numbers(bank.model.geom_size[table]))
    body = ET.SubElement(world, "body", name="object")
    ET.SubElement(body, "freejoint")
    ET.SubElement(body, "inertial", pos=numbers(variant.body["body_ipos"]),
                  quat=numbers(variant.body["body_iquat"]),
                  mass=str(float(variant.body["body_mass"]) * multiplier),
                  diaginertia=numbers(variant.body["body_inertia"] * multiplier))
    ET.SubElement(body, "geom", name="object_geom", type="mesh", mesh="mesh",
                  pos=numbers(-variant.source_center))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    return model


def excursion(trajectory):
    return float(np.linalg.norm(trajectory[:, :3] - trajectory[0, :3], axis=-1).max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--motion-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    config = load_config()
    config["prior"]["path"] = str(Path("runs/prior_coverage_20261023/position_rank6.npz").resolve())
    print("Building identical full object bank", flush=True)
    bank = ObjectBank(args.data_root, config)
    source = json.loads((args.motion_run / "report.json").read_text())
    trace = np.load(args.motion_run / "object_motion_1ms.npy", mmap_mode="r")
    choices = np.load(args.motion_run / "variant_index.npy")
    objects = ["073-g_lego_duplo", "061_foam_brick", "008_pudding_box",
               "006_mustard_bottle", "025_mug", "072-a_toy_airplane"]
    worlds = [max((row for row in source["per_world"] if row["object_id"] == name),
                  key=lambda row: row["max_position_excursion_m"])["world"] for name in objects]
    selected = choices[worlds]
    generator = torch.Generator(device="cuda:0").manual_seed(source["seed"])
    reconstructed = torch.randint(len(bank.variants), (source["worlds"],),
                                  generator=generator, device="cuda:0")
    np.testing.assert_array_equal(reconstructed.cpu().numpy(), choices)
    randoms = [torch.rand((source["worlds"],), generator=generator, device="cuda:0")[worlds]
               for _ in range(3)]
    multipliers = (0.5 + randoms[0]).cpu().numpy()
    env = WarpTask(bank, worlds=len(worlds), capture_physics=False)
    original_uniform = env.uniform
    calls = 0

    def uniform(shape):
        nonlocal calls
        calls += 1
        return randoms[calls - 1] if calls <= 3 else original_uniform(shape)

    def ready():
        raise InitialStateReady

    original_step = env.physics.step
    env.uniform, env.physics.step = uniform, ready
    try:
        env.reset(variant=env.tensor(selected, dtype=torch.long))
    except InitialStateReady:
        pass
    finally:
        env.uniform, env.physics.step = original_uniform, original_step
    np.testing.assert_allclose(env.mass_multiplier.cpu().numpy(), multipliers, rtol=1e-7)
    initial = np.asarray(trace[4000, worlds], dtype=np.float64)
    env.qpos[:, env.index.object_qpos:env.index.object_qpos + 7] = env.tensor(initial[:, :7])
    env.qvel[:, env.index.object_dof:env.index.object_dof + 6] = env.tensor(initial[:, 7:])
    wp.to_torch(env.physics.data.qacc_warmstart).zero_()
    env.physics.mw.forward(env.physics.model, env.physics.data)
    initial_qpos = env.qpos.cpu().numpy().copy()
    initial_qvel = env.qvel.cpu().numpy().copy()
    initial_cinert = wp.to_torch(env.physics.data.cinert).cpu().numpy().copy()
    gpu = np.empty((1001, len(worlds), 7), dtype=np.float32)
    gpu[0] = initial[:, :7]
    for step in range(1000):
        env.physics.step()
        gpu[step + 1] = env.qpos[:, env.index.object_qpos:env.index.object_qpos + 7].cpu().numpy()
    print("Warp control completed", flush=True)
    manifest = json.loads((args.data_root / "ycb/manifest.json").read_text())
    mesh_paths = {row["id"]: args.data_root / "ycb" / row["mesh"]
                  for row in manifest["objects"] if row.get("mesh")}
    results, saved = [], {"warp": gpu}
    for index, world in enumerate(worlds):
        variant, multiplier = bank.variants[int(selected[index])], float(multipliers[index])
        model = copy.copy(bank.model)
        body = env.index.object_body
        for field in BODY_FIELDS:
            value = variant.body[field]
            if field in ("body_mass", "body_inertia", "body_subtreemass"):
                value = value * multiplier
            getattr(model, field)[body] = value
        for geom in bank.object_geoms:
            model.geom_dataid[geom] = variant.mesh_id
            for field in GEOM_FIELDS:
                getattr(model, field)[geom] = variant.geom[field]
        data = mujoco.MjData(model)
        mujoco.mj_setConst(model, data)
        data.qpos[:], data.qvel[:] = initial_qpos[index], initial_qvel[index]
        data.ctrl[:] = env.ctrl[index].cpu().numpy()
        mujoco.mj_forward(model, data)
        cinert_error = float(np.max(np.abs(data.cinert[body] - initial_cinert[index, body])))
        full = np.empty((1001, 7))
        full[0] = data.qpos[-7:]
        for step in range(1000):
            mujoco.mj_step(model, data)
            full[step + 1] = data.qpos[-7:]
        small_model = standalone(bank, variant, multiplier, mesh_paths[variant.object_id])
        small = mujoco.MjData(small_model)
        small.qpos[:], small.qvel[:] = initial[index, :7], initial[index, 7:]
        mujoco.mj_forward(small_model, small)
        isolated = np.empty((1001, 7))
        isolated[0] = small.qpos
        for step in range(1000):
            mujoco.mj_step(small_model, small)
            isolated[step + 1] = small.qpos
        saved[f"cpu_full_{world}"] = full
        saved[f"cpu_isolated_{world}"] = isolated
        row = {"world": world, "object_id": variant.object_id, "scale": variant.scale,
               "mass_multiplier": multiplier,
               "mass_kg": float(variant.body["body_mass"]) * multiplier,
               "initial_cpu_warp_cinert_max_abs_error": cinert_error,
               "position_excursion_mm": {"original_4096": excursion(trace[4000:, world]) * 1000,
                                          "warp_6": excursion(gpu[:, index]) * 1000,
                                          "cpu_full_model": excursion(full) * 1000,
                                          "cpu_isolated": excursion(isolated) * 1000}}
        results.append(row)
        print(json.dumps(row), flush=True)
    np.savez_compressed(args.output / "trajectories.npz", **saved)
    report = {"scope": "same recorded 4s object state and physical parameters, 1s free dynamics",
              "robot_state": "home/reset; original robot trajectory was not recorded",
              "solver_warmstart": "zero, not a full-state replay of the source run",
              "source_motion_run": str(args.motion_run), "results": results,
              "parameters_changed": False,
              "source_sha256": {str(path): sha256(path) for path in (
                  Path(__file__), Path("src/boya_blind_grasp/task.py"),
                  Path("src/boya_blind_grasp/warp_task.py"), Path("configs/reproduction.toml"))}}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
