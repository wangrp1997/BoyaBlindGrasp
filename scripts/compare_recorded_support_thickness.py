"""Compare support-box thickness, a plane, or no support for recorded reset states.

Isolated object/table diagnostic, not a full-world or robot replay. Keeps the
object shape, initial state, mass, inertia and contact settings. Box and plane
comparisons retain the support height and xy; no-support mode retains gravity.
"""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from analyze_reset_support import cpu_scene
from compare_reference_tabletop_rest import metrics, run

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.task import ObjectBank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path,
                        default=Path("runs/remaining_reset_trace_support_4096_20261024"))
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--worlds", nargs="+", type=int, default=[863, 358, 3199, 595, 3177])
    parser.add_argument("--backend", choices=("cpu", "warp"), default="cpu")
    parser.add_argument("--collision-kernel", choices=("legacy", "support_v1"),
                        default="support_v1")
    parser.add_argument("--support", choices=("box", "plane", "none"), default="box")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads((args.run / "configuration.json").read_text())
    bank = ObjectBank(args.data_root, config)
    choices = np.load(args.run / "variant_index.npy")
    initial = np.load(args.run / "initial_world_state.npz")
    trace = np.load(args.run / "object_motion_1ms.npy", mmap_mode="r")
    manifest = json.loads((args.data_root / "ycb/manifest.json").read_text())
    paths = {row["id"]: args.data_root.resolve() / "ycb" / row["mesh"]
             for row in manifest["objects"] if row.get("mesh")}
    report = {"scope": __doc__, "backend": args.backend, "kernel": args.collision_kernel,
              "support": args.support, "seconds": args.seconds,
              "mujoco_version": mujoco.__version__, "script_sha256": sha256(__file__),
              "source_report_sha256": sha256(args.run / "report.json"), "results": []}
    for world in args.worlds:
        variant = bank.variants[int(choices[world])]
        base = cpu_scene(bank, variant, float(initial["mass_multiplier"][world]),
                         paths[variant.object_id])
        original_xml = args.output / f"world{world}_original.xml"
        mujoco.mj_saveLastXML(str(original_xml), base)
        for halfheight in ((0.3, 0.025) if args.support == "box" else (None,)):
            root = ET.parse(original_xml).getroot()
            table = root.find("worldbody/geom[@name='table']")
            size = np.fromstring(table.get("size"), sep=" ")
            position = np.fromstring(table.get("pos"), sep=" ")
            top = size[2] + position[2]
            if args.support == "box":
                size[2], position[2] = halfheight, top - halfheight
                table.set("size", " ".join(str(x) for x in size))
                table.set("pos", " ".join(str(x) for x in position))
            elif args.support == "plane":
                position[2] = top
                table.set("type", "plane")
                table.set("size", "0 0 .05")
                table.set("pos", " ".join(str(x) for x in position))
            else:
                root.find("worldbody").remove(table)
            model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
            # Export/import must preserve the original object and contact properties.
            for field in ("body_mass", "body_inertia", "body_ipos"):
                np.testing.assert_allclose(getattr(model, field), getattr(base, field),
                                           rtol=2e-5, atol=1e-9)
            for field in ("geom_friction", "geom_solref", "geom_solimp"):
                for geom in (("object_geom", "table") if args.support != "none"
                             else ("object_geom",)):
                    np.testing.assert_allclose(getattr(model, field)[model.geom(geom).id],
                                               getattr(base, field)[base.geom(geom).id],
                                               rtol=2e-5, atol=1e-9)
            data = mujoco.MjData(model)
            data.qpos[:], data.qvel[:] = trace[0, world, :7], trace[0, world, 7:]
            states, contacts, support = run(model, data, args.seconds, args.backend,
                                            args.collision_kernel)
            label = (f"world{world}_halfheight{halfheight:g}" if halfheight is not None
                     else f"world{world}_{args.support}")
            np.savez_compressed(args.output / f"{label}.npz", states=states,
                                contacts=contacts, support_force_z_N=support)
            row = {"world": world, "object_id": variant.object_id, "scale": variant.scale,
                   "support": args.support, "table_halfheight_m": halfheight,
                   "mass_kg": float(model.body_mass[-1]),
                   "last_second_contact_gaps": int((contacts[-1000:] == 0).sum()),
                   "trajectory": label + ".npz", **metrics(states, 0.001)}
            if args.support == "none":
                steps = len(states) - 1
                dt = float(model.opt.timestep)
                expected = (states[0, 9] * steps * dt
                            + model.opt.gravity[2] * dt * dt * steps * (steps + 1) / 2)
                measured = float(states[-1, 2] - states[0, 2])
                if contacts.any() or np.abs(measured - expected) > 1e-5:
                    raise AssertionError("Unsupported object must follow free-fall dynamics")
                row.update(expected_vertical_displacement_m=float(expected),
                           measured_vertical_displacement_m=measured,
                           freefall_error_m=abs(measured - expected))
            report["results"].append(row)
            (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
