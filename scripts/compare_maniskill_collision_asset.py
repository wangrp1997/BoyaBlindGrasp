"""Compare official ManiSkill YCB collision pieces in isolated MuJoCo scenes.

Asset transfer only: this does not execute SAPIEN or reproduce native PhysX.
Uses this project's contact parameters; no default task or model is changed.
"""

import argparse
import copy
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from compare_reference_tabletop_rest import metrics, run

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import repository_root


def numbers(values):
    return " ".join(str(float(x)) for x in values)


def scene(meshes, scale, table_halfheight=None):
    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", angle="radian")
    robot = ET.parse(repository_root() / "assets/robot.xml").getroot()
    root.append(copy.deepcopy(robot.find("option")))
    root.append(copy.deepcopy(robot.find("default")))
    asset = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    table = copy.deepcopy(ET.parse(repository_root() / "assets/scene.xml").getroot().find(
        "worldbody/geom[@name='table']"))
    table.attrib.pop("material")
    if table_halfheight is not None:
        size = np.fromstring(table.get("size"), sep=" ")
        position = np.fromstring(table.get("pos"), sep=" ")
        top = position[2] + size[2]
        size[2], position[2] = table_halfheight, top - table_halfheight
        table.set("size", numbers(size))
        table.set("pos", numbers(position))
    world.append(table)
    body = ET.SubElement(world, "body", name="object")
    ET.SubElement(body, "freejoint")
    for index, path in enumerate(meshes):
        key = f"piece{index}"
        ET.SubElement(asset, "mesh", name=key, file=str(path.resolve()),
                      scale=numbers([scale] * 3), inertia="convex")
        ET.SubElement(body, "geom", type="mesh", mesh=key, density="1000",
                      contype="1", conaffinity="3")
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, default=Path(
        "downloads/tabletop_environment_review_20261024/maniskill_ycb_assets/mani_skill2_ycb"))
    parser.add_argument("--backend", choices=("cpu", "warp"), default="cpu")
    parser.add_argument("--table-halfheight", type=float,
                        help="Diagnostic plate thickness; keep table top and xy unchanged")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    collision = args.asset_root / "models/022_windex_bottle/collision.ply"
    metadata = args.asset_root / "info_pick_v0.json"
    mesh = trimesh.load(collision, force="mesh", process=False)
    pieces = mesh.split(only_watertight=False)
    paths = []
    for index, piece in enumerate(pieces):
        path = args.output / f"piece_{index}.obj"
        piece.export(path)
        paths.append(path)
    merged = args.output / "combined.obj"
    mesh.export(merged)
    report = {"scope": __doc__, "backend": args.backend, "mujoco_version": mujoco.__version__,
              "collision_asset_sha256": sha256(collision), "metadata_sha256": sha256(metadata),
              "script_sha256": sha256(__file__), "piece_count": len(pieces),
              "table_halfheight_override_m": args.table_halfheight, "results": []}
    for scale in (1.0, 1.2):
        original = scene(paths, scale, args.table_halfheight)
        template = mujoco.MjModel.from_xml_string(ET.tostring(original, encoding="unicode"))
        inertial = {"pos": numbers(template.body_ipos[-1]),
                    "quat": numbers(template.body_iquat[-1]),
                    "mass": str(float(template.body_mass[-1])),
                    "diaginertia": numbers(template.body_inertia[-1])}
        for representation in ("six_native_convex_pieces", "merged_single_convex_hull"):
            xml = copy.deepcopy(original) if representation.startswith("six") else scene(
                [merged], scale, args.table_halfheight)
            body = xml.find("worldbody/body")
            ET.SubElement(body, "inertial", **inertial)
            # Identical mass/COM/inertia and source vertices between representations.
            for yaw in (0.0, 0.3):
                model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
                np.testing.assert_allclose(model.body_inertia[-1], template.body_inertia[-1])
                np.testing.assert_allclose(model.body_ipos[-1], template.body_ipos[-1])
                data = mujoco.MjData(model)
                table = model.geom("table").id
                top = float(model.geom_pos[table, 2] + model.geom_size[table, 2])
                data.qpos[:3] = [0.25, 0.15, top - mesh.vertices[:, 2].min() * scale]
                data.qpos[3:] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
                states, contacts, support = run(model, data, 5.0, args.backend)
                label = f"{representation}_{scale:g}_{yaw:g}"
                (args.output / f"{label}.xml").write_text(ET.tostring(xml, encoding="unicode"))
                np.savez_compressed(args.output / f"{label}.npz", states=states,
                                    contacts=contacts, support_force_z_N=support)
                row = {"representation": representation, "scale": scale, "yaw": yaw,
                       "mass_kg": float(model.body_mass[-1]), "density_source": "native 1000",
                       "last_second_contact_gaps": int((contacts[-1000:] == 0).sum()),
                       **metrics(states, 0.001)}
                report["results"].append(row)
                (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
