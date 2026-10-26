"""Check whole-outline normal repair on a real captured contact, without stepping."""

import argparse
import json
import shutil
from pathlib import Path

import mujoco
import numpy as np

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.mesh_normals import configure_polygon_normals
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--cpu-steps", type=int, default=0,
                        help="Optional fixed-control response from the captured state")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.output / "script_at_run.py")
    capture = args.capture
    config = json.loads((capture / "configuration.json").read_text())
    protocol = json.loads((capture / "protocol.json").read_text())
    event = json.loads((capture / "surface_peak_event.json").read_text())
    inspection = json.loads((capture / "surface_snapshot_inspection.json").read_text())
    item, world = event["object"], event["world"]
    names = inspection["GPU_contacts_against_original_CAD"][0]["collision_geoms"]
    bank = ObjectBank(protocol["data_root"], config,
                      object_ids=[item["id"]], scales=[item["scale"]])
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

    def contacts():
        mujoco.mj_fwdPosition(model, data)
        return [
            {"depth_mm": -float(c.dist) * 1000, "normal": c.frame[:3].tolist()}
            for c in data.contact if set(map(int, c.geom)) == pair
        ]

    report = {"scope": __doc__, "capture": str(capture), "event": event,
              "collision_geoms": names, "original_contacts": contacts()}
    unchanged = {name: getattr(model, name).copy() for name in (
        "mesh_vert", "mesh_face", "mesh_polyvert", "mesh_pos", "mesh_quat",
        "body_mass", "body_inertia", "dof_damping", "dof_armature", "jnt_range",
        "actuator_gainprm", "actuator_biasprm", "actuator_forcerange",
        "geom_friction", "geom_solref", "geom_solimp")}
    original = model.mesh_polynormal.copy()
    report["repair"] = configure_polygon_normals(
        model, {"mesh_polygon_normal_mode": "newell_v1"}
    )
    corrected = model.mesh_polynormal.copy()
    report["corrected_contacts"] = contacts()
    angles = np.rad2deg(np.arccos(np.clip(np.einsum("ij,ij->i", original, corrected), -1, 1)))
    object_geom = next(g for g in pair if model.geom_bodyid[g] == env.index.object_body)
    mesh = int(model.geom_dataid[object_geom])
    first, count = int(model.mesh_polyadr[mesh]), int(model.mesh_polynum[mesh])
    selected = first + int(np.argmax(angles[first:first + count]))
    report["isolated_polygon"] = {
        "mesh": model.mesh(mesh).name, "id": selected,
        "vertices": int(model.mesh_polyvertnum[selected]), "angle_deg": float(angles[selected]),
        "original": original[selected].tolist(), "newell": corrected[selected].tolist(),
    }
    start, size = model.mesh_polyvertadr[selected], model.mesh_polyvertnum[selected]
    indices = model.mesh_polyvert[start:start + size] + model.mesh_vertadr[mesh]
    outline = model.mesh_vert[indices].astype(float)
    first, second = outline[1] - outline[0], outline[2] - outline[0]
    report["isolated_polygon"].update(
        outline_vertices=outline.tolist(),
        first_three_relative_cross=float(np.linalg.norm(np.cross(first, second))
                                         / (np.linalg.norm(first) * np.linalg.norm(second))),
    )
    model.mesh_polynormal[:] = original
    model.mesh_polynormal[selected] = corrected[selected]
    report["only_one_polygon_repaired_contacts"] = contacts()
    model.mesh_polynormal[:] = corrected
    contacts()
    report["unchanged_model_fields"] = {
        name: bool(np.array_equal(getattr(model, name), values))
        for name, values in unchanged.items()
    }
    report["triangular_normals_unchanged"] = bool(np.array_equal(
        original[model.mesh_polyvertnum == 3], corrected[model.mesh_polyvertnum == 3]))
    report["multiccd_enabled"] = not bool(
        model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_MULTICCD))
    if args.cuda:
        from boya_blind_grasp.warp_backend import WarpPhysics

        physics = WarpPhysics(model, data, worlds=1, contacts_per_world=1024,
                              constraints_per_world=2048, collision_kernel="support_v1")
        physics.mw.forward(physics.model, physics.data)
        physics.wp.synchronize()
        contact = physics.data.contact
        count = int(physics.data.nacon.numpy()[0])
        selected = np.array([set(map(int, g)) == pair for g in contact.geom.numpy()[:count]])
        report["Warp_corrected_depths_mm"] = (
            -1000 * contact.dist.numpy()[:count][selected]).tolist()
    report["contact_comparison_physics_steps"] = 0
    if args.cpu_steps:
        if args.cpu_steps < 0:
            raise ValueError("Nonnegative response duration required")
        initial = {name: getattr(data, name).copy() for name in ("qpos", "qvel", "ctrl")}
        responses = {}
        for mode, normals in (("compiled", original), ("newell_v1", corrected)):
            model.mesh_polynormal[:] = normals
            mujoco.mj_resetData(model, data)
            for name, value in initial.items():
                getattr(data, name)[:] = value
            depth, speed, wrist_speed, max_constraint_force = [], [], [], []
            start = data.qpos[env.index.object_qpos:env.index.object_qpos + 3].copy()
            for _ in range(args.cpu_steps):
                mujoco.mj_step(model, data)
                depth.append(max((-float(c.dist) * 1000 for c in data.contact
                                  if set(map(int, c.geom)) == pair), default=0.0))
                speed.append(float(np.linalg.norm(data.qvel[-6:-3])))
                wrist_speed.append(float(abs(data.qvel[env.index.palm_dofs[-2:]]).max()))
                max_constraint_force.append(float(abs(data.qfrc_constraint).max()))
            responses[mode] = {
                "steps": args.cpu_steps, "dt": model.opt.timestep,
                "pair_depth_max_mm": max(depth), "object_speed_max_m_s": max(speed),
                "wrist_speed_max_rad_s": max(wrist_speed),
                "generalized_constraint_force_max": max(max_constraint_force),
                "object_displacement_mm": float(np.linalg.norm(
                    data.qpos[env.index.object_qpos:env.index.object_qpos + 3] - start) * 1000),
                "scope": "constant captured actuator control, not original policy continuation",
            }
        report["CPU_fixed_control_response"] = responses
        model.mesh_polynormal[:] = corrected
    report["source_sha256"] = {str(Path(__file__)): sha256(__file__)}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
