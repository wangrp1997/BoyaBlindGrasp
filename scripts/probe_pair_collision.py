"""Compare native collision paths on a reduced, non-integrated two-mesh case.

These switches are diagnostic only. They do not change the training profile.
Optionally verify that recompilation retained the saved world-space point sets.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import cKDTree

from boya_blind_grasp.datasets import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    args = parser.parse_args()
    source = args.capture / "pair_case.xml"
    model = mujoco.MjModel.from_xml_path(str(source))
    data = mujoco.MjData(model)
    original_flags = model.opt.disableflags
    cases = {}
    for name, extra in (
        ("current", 0),
        ("no_multiccd", int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)),
        ("libccd", int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)),
    ):
        model.opt.disableflags = original_flags | extra
        mujoco.mj_fwdPosition(model, data)
        cases[name] = {
            "contact_depths_mm": [-float(c.dist) * 1000 for c in data.contact],
            "distance_query_mm": float(mujoco.mj_geomDistance(model, data, 0, 1, 1.0, None)) * 1000,
        }
    report = {
        "scope": __doc__,
        "results": cases,
        "source_sha256": {
            p.name: sha256(p)
            for p in (source, Path(__file__), *args.capture.glob("pair_mesh_*.obj"))
        },
    }
    reference = args.capture / "pair_expected_vertices.npz"
    if reference.exists():
        errors = {}
        with np.load(reference) as expected:
            for name in expected.files:
                geom = model.geom(name).id
                mesh = model.geom_dataid[geom]
                start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                actual = (
                    model.mesh_vert[start : start + count].astype(float)
                    @ data.geom_xmat[geom].reshape(3, 3).T
                    + data.geom_xpos[geom]
                )
                errors[name] = max(
                    float(cKDTree(actual).query(expected[name])[0].max()),
                    float(cKDTree(expected[name]).query(actual)[0].max()),
                )
        report["world_vertex_bidirectional_max_error_m"] = errors
    output = args.capture / "pair_algorithm_comparison.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
