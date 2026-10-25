"""Probe frozen missing-contact states, optionally printing unmodified CCD phase outputs."""

import argparse
import inspect
import json
import sys
import types
from pathlib import Path

import mujoco
import mujoco_warp as mw
import numpy as np
import warp as wp
from mujoco_warp._src import collision_convex as cc
from mujoco_warp._src import collision_gjk as cg
from mujoco_warp._src.collision_core import Geom
from mujoco_warp._src.types import mat43

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.robot import repository_root

ORIGINAL_GJK = cg.gjk_phase
ORIGINAL_RAW_GJK = cg.gjk
ORIGINAL_POLY3 = cg._polytope3
ORIGINAL_POLY4 = cg._polytope4


@wp.func
def trace_raw_gjk(
    tolerance: float,
    iterations: int,
    geom1: Geom,
    geom2: Geom,
    x1: wp.vec3,
    x2: wp.vec3,
    type1: int,
    type2: int,
    cutoff: float,
    discrete: bool,
):
    result = ORIGINAL_RAW_GJK(
        tolerance, iterations, geom1, geom2, x1, x2, type1, type2, cutoff, discrete
    )
    wp.printf(
        "RAW_GJK tolerance=%.12g iterations=%d dist=%.12g dim=%d separated=%d\n",
        tolerance,
        iterations,
        result.dist,
        result.dim,
        int(result.separated),
    )
    return result


@wp.func
def trace_gjk(
    tolerance: float,
    cutoff: float,
    iterations: int,
    geom1: Geom,
    geom2: Geom,
    type1: int,
    type2: int,
    x1: wp.vec3,
    x2: wp.vec3,
):
    needs, dist, count, w1, w2, result, g1, g2 = ORIGINAL_GJK(
        tolerance, cutoff, iterations, geom1, geom2, type1, type2, x1, x2
    )
    wp.printf(
        "GJK needs_epa=%d dist=%.12g dim=%d separated=%d\n",
        int(needs),
        dist,
        result.dim,
        int(result.separated),
    )
    return needs, dist, count, w1, w2, result, g1, g2


@wp.func
def trace_poly4(
    pt: cg.Polytope,
    simplex: mat43,
    simplex1: mat43,
    simplex2: mat43,
    index1: wp.vec4i,
    index2: wp.vec4i,
):
    poly, result = ORIGINAL_POLY4(pt, simplex, simplex1, simplex2, index1, index2)
    wp.printf("POLY4 status=%d\n", poly.status)
    return poly, result


@wp.func
def trace_poly3(
    pt: cg.Polytope,
    dist: float,
    simplex: mat43,
    simplex1: mat43,
    simplex2: mat43,
    index1: wp.vec4i,
    index2: wp.vec4i,
    geom1: Geom,
    geom2: Geom,
    type1: int,
    type2: int,
):
    poly = ORIGINAL_POLY3(
        pt, dist, simplex, simplex1, simplex2, index1, index2, geom1, geom2, type1, type2
    )
    wp.printf("POLY3 status=%d\n", poly.status)
    return poly


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-phases", action="store_true")
    parser.add_argument("--trace-internals", action="store_true")
    parser.add_argument(
        "--skip-discrete-gap-exit",
        action="store_true",
        help="Diagnostic: reject negative duality gaps as discrete convergence",
    )
    parser.add_argument("--precise-triangle", action="store_true")
    parser.add_argument("--precise-simplex", action="store_true")
    parser.add_argument("--exact-direction-support", action="store_true")
    parser.add_argument("--precise-support", action="store_true")
    parser.add_argument("--robust-fallback", action="store_true")
    parser.add_argument("--height-offset", type=float, default=0.0)
    parser.add_argument("--samples-per-object", type=int, default=3)
    parser.add_argument(
        "--ccd-iterations",
        type=int,
        help="Frozen-state diagnostic override, no task defaults changed",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh probe output")
    wp.config.kernel_cache_dir = str(repository_root() / "runs/warp_cache")
    wp.init()
    wp.set_device("cuda:0")
    if (
        args.precise_triangle
        or args.precise_simplex
        or args.exact_direction_support
        or args.precise_support
        or args.robust_fallback
    ):
        from boya_blind_grasp.warp_collision import install_candidate

        install_candidate(
            precise_triangle=not args.robust_fallback,
            precise_simplex=args.precise_simplex,
            exact_direction=args.exact_direction_support,
            precise_support=args.precise_support,
            robust_fallback=args.robust_fallback,
        )
    if args.trace_phases:
        # Wrappers print return values from original functions; no shared files change.
        cc.gjk_phase, cg._polytope3, cg._polytope4 = trace_gjk, trace_poly3, trace_poly4
        cg.gjk = trace_raw_gjk
        if args.robust_fallback:
            from boya_blind_grasp.warp_collision import robust_gjk_phase

            cc.gjk_phase = robust_gjk_phase
    if args.trace_internals or args.skip_discrete_gap_exit:
        # Keep the installed source read-only; save the instrumented diagnostic
        # in runs so Warp can resolve its source during compilation.
        original = inspect.getsource(ORIGINAL_RAW_GJK.func)
        original = original.replace("def gjk(", "def trace_gjk_internals(", 1)
        if args.skip_discrete_gap_exit:
            original = original.replace(
                "if wp.dot(x_k, x_k - simplex[n]) < epsilon:",
                "if not is_discrete and wp.dot(x_k, x_k - simplex[n]) < epsilon:",
                1,
            )
        lines, break_id = [], 0
        for line in original.splitlines():
            if "for _ in range(gjk_iterations):" in line:
                lines.append("  iteration = int(0)")
                lines.append(line)
                lines.append("    iteration += 1")
                continue
            if line.strip() == "break":
                break_id += 1
                indent = line[: len(line) - len(line.lstrip())]
                lines.append(
                    indent
                    + 'wp.printf("GJK_BREAK id='
                    + str(break_id)
                    + ' n=%d iteration=%d norm=%.12g previous=%.12g\\n", '
                    + "n, iteration, xnorm, xnorm_prev)"
                )
                if break_id == 2:
                    lines.append(
                        indent
                        + 'wp.printf("DUALITY_GAP %.12g\\n", '
                        + "wp.dot(x_k, x_k - simplex[n]))"
                    )
            lines.append(line)
        path = args.output.with_suffix(".instrumented.py")
        path.write_text("\n".join(lines) + "\n")
        module = types.ModuleType("boya_gjk_internal_trace")
        module.__dict__.update({k: v for k, v in vars(cg).items() if not k.startswith("__")})
        module.__file__ = str(path.resolve())
        sys.modules[module.__name__] = module
        exec(compile(path.read_text(), module.__file__, "exec"), module.__dict__)
        cg.gjk = module.trace_gjk_internals
    cases = [
        ("object_support_cause_20261024_v1", "073-g_lego_duplo"),
        ("object_support_cause_20261024_v1", "061_foam_brick"),
        ("object_support_cause_20261024_controls", "025_mug"),
        ("object_support_cause_20261024_controls", "072-a_toy_airplane"),
    ]
    rows = []
    for run, name in cases:
        path = repository_root() / "runs" / run
        saved = np.load(path / f"{name}_box_warp.npz")
        missing = np.flatnonzero(saved["contacts"][..., 4].sum(-1) == 0)
        model = mujoco.MjModel.from_xml_path(str(path / f"{name}_box.xml"))
        if args.ccd_iterations is not None:
            model.opt.ccd_iterations = args.ccd_iterations
        data, device_model = mujoco.MjData(model), mw.put_model(model)
        for step in missing[: args.samples_per_object]:
            print(f"Probing {name} step={step}", flush=True)
            data.qpos[:], data.qvel[:] = saved["states"][step, :7], saved["states"][step, 7:]
            data.qpos[2] += args.height_offset
            mujoco.mj_forward(model, data)
            device_data = mw.put_data(model, data, nconmax=32, njmax=96)
            mw.forward(device_model, device_data)
            wp.synchronize()
            row = {
                "object_id": name,
                "step": int(step),
                "cpu_contacts": data.ncon,
                "cpu_min_distance": min((contact.dist for contact in data.contact), default=None),
                "warp_broadphase_candidates": int(device_data.ncollision.numpy()[0]),
                "warp_contacts": int(device_data.nacon.numpy()[0]),
                "warp_constraint_force": device_data.qfrc_constraint.numpy()[0].tolist(),
            }
            print(json.dumps(row), flush=True)
            rows.append(row)
    args.output.write_text(
        json.dumps(
            {
                "phase_wrappers": args.trace_phases,
                "results": rows,
                "ccd_iterations_override": args.ccd_iterations,
                "script_sha256": sha256(Path(__file__)),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
