"""Independent same-state rim/pinch feasibility tests using the current CPU driver.

This supplies privileged scripted palm goals and scripted, PCA-constrained fingers.
It is neither a learned-policy evaluation nor a production controller change.
No object pose, velocity or applied force is changed after the accepted reset.
"""

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from boya_blind_grasp.grasp_planning import GraspGeometry, absolute_jacobian, rotation_error
from boya_blind_grasp.robot import FINGER_JOINTS
from boya_blind_grasp.task import ObjectBank, PaperTaskEnv, load_config


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


class PinchGeometry(GraspGeometry):
    def __init__(self, env):
        super().__init__(env)
        self.env = env

    def projected(self, raw):
        return np.clip(self.env.prior.project(raw), *self.index.finger_limits.T)

    def fit_pinch(self, rotation, raw, anchor, selected=(0, 1), evaluations=35):
        self.apply(np.array([0.0, 0.07, 0.13]), rotation, self.projected(raw))
        tips = np.array(
            [
                self.rotation.T @ (self.data.geom_xpos[self.distal[i]] - self.origin)
                for i in selected
            ]
        )
        offset = rotation.T @ (self.object_position - anchor) + tips.mean(axis=0)
        low = np.r_[offset - [0.035, 0.035, 0.045], self.index.finger_limits[:, 0] + 1e-5]
        high = np.r_[offset + [0.035, 0.035, 0.045], self.index.finger_limits[:, 1] - 1e-5]
        initial = np.clip(np.r_[offset, raw], low + 1e-7, high - 1e-7)

        def residual(x):
            position = self.apply(x[:3], rotation, self.projected(x[3:]))
            gaps, normals, points = [], [], []
            for i in selected:
                g = self.distal[i]
                distance, endpoints = self.distance(g, endpoint=True)
                gaps.append(distance - 0.0004)
                direction = endpoints[:3] - endpoints[3:]
                if distance < 0:
                    direction *= -1
                direction /= max(np.linalg.norm(direction), 1e-9)
                normal = self.data.xmat[self.model.geom_bodyid[g]].reshape(3, 3) @ np.array(
                    [0.0, -1.0 if i == 0 else 1.0, 0.0]
                )
                normals.append(0.012 * max(0.0, 0.65 - normal @ direction))
                # Keep selected contacts at the requested rim/handle region.
                world_point = position + rotation @ self.rotation.T @ (endpoints[:3] - self.origin)
                points.extend(0.25 * (world_point - anchor))
            penetration = [5 * max(0.0, -0.0002 - self.distance(g)) for g in self.hand]
            table = 7 * np.maximum(0.0, 0.001 - self.clearances(position, rotation))
            self_collision = [
                5
                * max(0.0, 0.0001 - mujoco.mj_geomDistance(self.model, self.data, a, b, 0.05, None))
                for a, b in self.self_pairs
            ]
            return np.r_[
                gaps,
                normals,
                points,
                penetration,
                table,
                self_collision,
                0.0003 * (x[3:] - raw),
                0.005 * (x[:3] - offset),
            ]

        begin = time.monotonic()
        fit = least_squares(
            residual,
            initial,
            bounds=(low, high),
            max_nfev=evaluations,
            jac=lambda x: absolute_jacobian(
                residual, x, np.r_[np.full(3, 1e-4), np.full(16, 1e-3)]
            ),
            x_scale=np.r_[np.full(3, 0.05), np.ones(16)],
            ftol=1e-6,
            xtol=1e-6,
            gtol=1e-7,
        )
        q = self.projected(fit.x[3:])
        position = self.apply(fit.x[:3], rotation, q)
        gaps = np.array([self.distance(g) for g in self.distal])
        all_gaps = np.array([self.distance(g) for g in self.hand])
        table = self.clearances(position, rotation)
        self_gaps = [
            mujoco.mj_geomDistance(self.model, self.data, a, b, 0.05, None)
            for a, b in self.self_pairs
        ]
        ik = self.solve_ik(position, rotation, q)
        feasible = (
            max(abs(gaps[list(selected)])) < 0.004
            and all_gaps.min() >= -0.001
            and table.min() >= 0.0005
            and min(self_gaps) >= -0.001
            and ik["position_error_mm"] < 3
            and ik["rotation_error_deg"] < 2
        )
        return dict(
            palm_position=position.tolist(),
            palm_rotation=rotation.tolist(),
            raw_fingers=fit.x[3:].tolist(),
            physical_fingers=q.tolist(),
            object_in_palm=fit.x[:3].tolist(),
            selected=list(selected),
            anchor=anchor.tolist(),
            cost=float(fit.cost),
            evaluations=int(fit.nfev),
            wall_seconds=time.monotonic() - begin,
            geometric_candidate=bool(feasible),
            distal_gaps_mm=(gaps * 1000).tolist(),
            minimum_hand_object_gap_mm=float(all_gaps.min() * 1000),
            minimum_table_clearance_mm=float(table.min() * 1000),
            minimum_self_gap_mm=float(min(self_gaps) * 1000),
            ik=ik,
            active_object_pieces=len(self.objects),
        )


class DiagnosticPalm:
    """Delegate each physics step to the production bounded arm IK/servo."""

    def __init__(self, env):
        self.env, self.original = env, env.palm
        self.limits = self.original.limits
        self.position = env.data.site_xpos[env.index.palm_site].copy()
        self.rotation = env.reach_rotation.copy()

    def command(self, data, previous, goal, rotation, dt):
        # Scripted activation separates hand feasibility from the teacher's score/FSM.
        self.env.engaged = True
        return self.original.command(data, previous, self.position, self.rotation, dt)


def copy_initial(source, destination):
    """Restore common model, integration, controller, history, task and RNG state."""
    excluded = {"bank", "model", "data", "index", "palm", "surfaces", "prior", "rng"}
    for name, value in vars(source).items():
        if name not in excluded:
            setattr(destination, name, copy.deepcopy(value))
    for name in (
        "body_mass",
        "body_inertia",
        "geom_friction",
        "geom_contype",
        "geom_conaffinity",
        "geom_size",
        "geom_pos",
        "geom_quat",
        "actuator_gainprm",
        "actuator_biasprm",
    ):
        getattr(destination.model, name)[:] = getattr(source.model, name)
    mujoco.mj_copyData(destination.data, destination.model, source.data)
    destination.rng.bit_generator.state = copy.deepcopy(source.rng.bit_generator.state)
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    states = []
    for env in (source, destination):
        state = np.empty(mujoco.mj_stateSize(env.model, spec))
        mujoco.mj_getState(env.model, env.data, state, spec)
        states.append(state)
    assert np.array_equal(*states), (
        "Paired branches must share the complete initial integration state"
    )
    return hashlib.sha256(states[0].tobytes()).hexdigest()


def run(env, position, rotation, raw, out, *, squeeze_extra=0.06):
    out.mkdir(parents=True, exist_ok=True)
    mujoco.mj_saveModel(env.model, str(out / "model.mjb"), None)
    dt = env.task["physics_dt"]
    initial = env.data.qpos[env.index.object_qpos : env.index.object_qpos + 3].copy()
    target_object = initial + [0, 0, 0.15]
    low, high = env.index.finger_limits.T
    raw = np.clip(raw, low, high)
    opened = env.open_pose.copy()
    squeeze = raw.copy()
    for i, name in enumerate(FINGER_JOINTS):
        if name in ("THJ4", "THJ3") or name.endswith("J4"):
            opened[i] = raw[i]
        else:
            squeeze[i] += squeeze_extra
    squeeze = np.clip(squeeze, low, high)
    controller = DiagnosticPalm(env)
    env.palm = controller
    rows, stages = [], []
    hand_bodies = set(map(int, env.index.contact_bodies))
    table_geom = env.model.geom("table").id
    state = dict(
        ticks=0,
        consecutive=0,
        longest=0,
        max_lift=0.0,
        max_overlap=0.0,
        max_wrist=0.0,
        max_speed=0.0,
        max_force=0.0,
        max_hand_table_force=0.0,
    )
    phase, touch_links = "", set()
    force = np.empty(6)
    contact_samples = []

    def observe(e):
        state["ticks"] += 1
        ho, ot, ht, normal_force = 0, 0, 0, 0.0
        links = set()
        overlap = 0.0
        for i, c in enumerate(e.data.contact):
            a, b = int(c.geom1), int(c.geom2)
            ba, bb = int(e.model.geom_bodyid[a]), int(e.model.geom_bodyid[b])
            if c.dist > 0:
                continue
            mujoco.mj_contactForce(e.model, e.data, i, force)
            fn = max(0.0, float(force[0]))
            if (
                ba == e.index.object_body
                and bb in hand_bodies
                or bb == e.index.object_body
                and ba in hand_bodies
            ):
                overlap = max(overlap, -float(c.dist))
                if fn > 1e-5:
                    ho += 1
                    normal_force += fn
                    links.add(
                        mujoco.mj_id2name(
                            e.model,
                            mujoco.mjtObj.mjOBJ_BODY,
                            bb if ba == e.index.object_body else ba,
                        )
                    )
            if (
                ba == e.index.object_body
                and b == table_geom
                or bb == e.index.object_body
                and a == table_geom
            ) and fn > 1e-5:
                ot += 1
            if (
                ba in hand_bodies and b == table_geom or bb in hand_bodies and a == table_geom
            ) and fn > 1e-5:
                ht += 1
                state["max_hand_table_force"] = max(state["max_hand_table_force"], fn)
        touch_links.update(links)
        obj = e.data.qpos[e.index.object_qpos : e.index.object_qpos + 3].copy()
        lift = float(obj[2] - initial[2])
        valid = (
            phase in ("lift", "hold")
            and lift >= 0.10
            and ot == 0
            and ho > 0
            and np.linalg.norm(obj - target_object) < 0.10
        )
        state["consecutive"] = state["consecutive"] + 1 if valid else 0
        state["longest"] = max(state["longest"], state["consecutive"])
        state["max_lift"] = max(state["max_lift"], lift)
        state["max_overlap"] = max(state["max_overlap"], overlap)
        state["max_force"] = max(state["max_force"], normal_force)
        wrist = e.data.qpos[e.index.palm_qpos[-2:]]
        bounds = controller.limits[-2:]
        state["max_wrist"] = max(
            state["max_wrist"], float(np.maximum(bounds[:, 0] - wrist, wrist - bounds[:, 1]).max())
        )
        state["max_speed"] = max(
            state["max_speed"], float(abs(e.data.qvel[e.index.finger_dofs]).max())
        )
        assert not np.any(e.data.xfrc_applied), "External applied object/body force forbidden"
        assert not np.any(e.data.qfrc_applied[e.index.object_dof : e.index.object_dof + 6])
        if state["ticks"] % 40 == 0:
            rows.append(
                dict(
                    time=state["ticks"] * dt,
                    qpos=e.data.qpos.copy(),
                    qvel=e.data.qvel.copy(),
                    object=obj,
                    phase=phase,
                    palm=e.data.site_xpos[e.index.palm_site].copy(),
                    hand_object_contacts=ho,
                    object_table_contacts=ot,
                    hand_table_contacts=ht,
                    hand_object_force=normal_force,
                    hand_object_overlap=overlap,
                )
            )
            if ho:
                contact_samples.append(
                    dict(time=state["ticks"] * dt, links=sorted(links), normal_force=normal_force)
                )

    def segment(name, duration, goal, target, interpolate=True):
        nonlocal phase
        phase = name
        start = controller.position.copy()
        start_q = segment.last_raw.copy()
        start_r = controller.rotation.copy()
        slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([start_r, rotation])))
        n = round(duration / env.policy_dt)
        for i in range(n):
            alpha = (i + 1) / n if interpolate else 1.0
            smooth = alpha * alpha * (3 - 2 * alpha)
            controller.position = start + smooth * (goal - start)
            controller.rotation = slerp(smooth).as_matrix()
            command = start_q + smooth * (target - start_q)
            env.engaged = True
            env.step(np.r_[command, 0.0], observer=observe)
        segment.last_raw = target.copy()
        stages.append(
            dict(
                stage=name,
                time=state["ticks"] * dt,
                palm_error_mm=float(
                    np.linalg.norm(env.data.site_xpos[env.index.palm_site] - goal) * 1000
                ),
                rotation_error_deg=float(
                    np.rad2deg(
                        np.linalg.norm(
                            rotation_error(
                                rotation, env.data.site_xmat[env.index.palm_site].reshape(3, 3)
                            )
                        )
                    )
                ),
                object_lift_mm=float(
                    (env.data.qpos[env.index.object_qpos + 2] - initial[2]) * 1000
                ),
            )
        )
        print(json.dumps({"stage": name, **stages[-1]}), flush=True)

    segment.last_raw = env.open_pose.copy()
    failure = None
    begin = time.monotonic()
    try:
        above = position + [0, 0, 0.12]
        segment("approach_above", 4.0, above, opened)
        segment("align_above", 1.0, above, opened, False)
        segment("descend", 2.5, position, opened)
        segment("align_grasp", 0.8, position, opened, False)
        segment("close", 3.0, position, raw)
        segment("squeeze", 0.8, position, squeeze)
        segment("lift", 3.0, position + [0, 0, 0.15], squeeze)
        segment("hold", 3.0, position + [0, 0, 0.15], squeeze, False)
    except (FloatingPointError, AssertionError, RuntimeError) as error:
        failure = str(error)
    finally:
        env.palm = controller.original
    if rows:
        np.savez_compressed(
            out / "trajectory.npz", **{k: np.asarray([r[k] for r in rows]) for k in rows[0]}
        )
    result = dict(
        success=state["longest"] * dt >= 2.0,
        failure=failure,
        maximum_object_lift_mm=state["max_lift"] * 1000,
        longest_valid_hold_seconds=state["longest"] * dt,
        maximum_wrist_overrun_deg=float(np.rad2deg(max(0.0, state["max_wrist"]))),
        maximum_actual_finger_speed_rad_s=state["max_speed"],
        maximum_hand_object_proxy_overlap_mm=state["max_overlap"] * 1000,
        maximum_hand_object_normal_force_n=state["max_force"],
        maximum_hand_table_contact_force_n=state["max_hand_table_force"],
        contacted_links=sorted(touch_links),
        stages=stages,
        final_horizontal_displacement_mm=float(
            np.linalg.norm(
                env.data.qpos[env.index.object_qpos : env.index.object_qpos + 2] - initial[:2]
            )
            * 1000
        ),
        wall_seconds=time.monotonic() - begin,
        learned_policy=False,
        scripted_hand_activation=True,
        production_step_and_pca_retained=True,
        object_forces_or_pose_writes_after_reset=False,
    )
    write_json(out / "contact_samples.json", contact_samples)
    write_json(out / "report.json", result)
    return result


def seeds(env, geometry, raw):
    obj = geometry.object_position
    variant = env.bank.variants[env.variant_index]
    vertices = np.asarray(variant.vertices) @ geometry.object_rotation.T + obj
    ztop = vertices[:, 2].max()
    result = []
    if variant.object_id == "030_fork":
        axis = geometry.object_rotation[:, 0].copy()
        axis[2] = 0
        axis /= np.linalg.norm(axis)
        for along, region in ((-0.055, "head"), (0.055, "handle")):
            point = obj + axis * along
            nearby = vertices[np.linalg.norm(vertices[:, :2] - point[:2], axis=1) < 0.025]
            point[2] = (nearby[:, 2].min() + nearby[:, 2].max()) / 2 if len(nearby) else obj[2]
            for yaw in (0.0, 90.0):
                r = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ env.reach_rotation
                result.append((region + f"_yaw{yaw:g}", r, point.copy(), (0, 1)))
    elif variant.object_id in ("024_bowl", "029_plate"):
        for yaw in (0.0, -60.0, 60.0, 180.0):
            rz = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
            direction = rz @ np.array([-1.0, 0, 0])
            proj = (vertices - obj) @ direction
            edge = vertices[proj >= np.quantile(proj, 0.97)]
            point = edge.mean(axis=0)
            point[2] = min(ztop - 0.002, edge[:, 2].max() - 0.001)
            r = rz @ env.reach_rotation
            result.append((f"rim_yaw{yaw:g}", r, point, (0, 1)))
    else:
        result.append(("center_wrap", env.reach_rotation, obj.copy(), (0, 1, 2, 3, 4)))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--cases",
        nargs="+",
        default=[
            "004_sugar_box:0",
            "024_bowl:0",
            "024_bowl:1",
            "029_plate:0",
            "029_plate:1",
            "030_fork:0",
            "030_fork:1",
        ],
    )
    p.add_argument("--evaluations", type=int, default=35)
    p.add_argument("--top", type=int, default=1)
    p.add_argument("--plan-only", action="store_true")
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    config_path = args.workspace / "configs/lift_reward_multistable_formal.toml"
    config = load_config(config_path)
    config["prior"]["path"] = str(root / "runs/prior_coverage_20261023/position_rank6.npz")
    args.output.mkdir(parents=True, exist_ok=True)
    ids = sorted({s.split(":")[0] for s in args.cases})
    print("Creating bank", flush=True)
    bank = ObjectBank(root / "datasets", config, object_ids=ids, scales=[1.0])
    templates = json.loads((root / "configs/cpu_grasp_baseline.json").read_text())
    raw = np.array([templates["grasp_fingers"][n] for n in FINGER_JOINTS])
    results = []
    for case in args.cases:
        object_id, support = case.split(":")
        support = int(support)
        case_dir = args.output / f"{object_id}_pose{support}"
        case_dir.mkdir(parents=True, exist_ok=True)
        common = PaperTaskEnv(bank, seed=0, evaluation=True)
        idx = next(i for i, v in enumerate(bank.variants) if v.object_id == object_id)
        common.reset(variant=idx, randomize=False, support_pose=support)
        geometry = PinchGeometry(common)
        print("CASE " + case, flush=True)
        plan_path = case_dir / "candidates.json"
        if plan_path.exists():
            candidates = json.loads(plan_path.read_text())
        else:
            candidates = []
            for name, rotation, anchor, selected in seeds(common, geometry, raw):
                candidate = geometry.fit_pinch(
                    rotation, raw, anchor, selected, evaluations=args.evaluations
                )
                candidate["name"] = name
                candidates.append(candidate)
                write_json(plan_path, candidates)
                print(json.dumps(candidate), flush=True)
        candidates.sort(key=lambda c: (not c["geometric_candidate"], c["cost"]))
        record = dict(case=case, scale=1.0, candidates=candidates, branches=[])
        if not args.plan_only:
            for candidate in candidates[: args.top]:
                pair_dir = case_dir / candidate["name"]
                for branch in ("fixed", "fitted"):
                    env = PaperTaskEnv(bank, seed=0, evaluation=True)
                    env.reset(variant=idx, randomize=False, support_pose=support)
                    state_hash = copy_initial(common, env)
                    position = (
                        common.reach_position.copy()
                        if branch == "fixed"
                        else np.asarray(candidate["palm_position"])
                    )
                    rotation = (
                        common.reach_rotation.copy()
                        if branch == "fixed"
                        else np.asarray(candidate["palm_rotation"])
                    )
                    branch_dir = pair_dir / branch
                    report_path = branch_dir / "report.json"
                    if report_path.exists():
                        result = json.loads(report_path.read_text())
                    else:
                        print("RUN " + str(branch_dir), flush=True)
                        result = run(
                            env,
                            position,
                            rotation,
                            np.asarray(candidate["raw_fingers"]),
                            branch_dir,
                        )
                    record["branches"].append(
                        dict(
                            candidate=candidate["name"],
                            branch=branch,
                            initial_integration_sha256=state_hash,
                            **result,
                        )
                    )
                    write_json(case_dir / "report.json", record)
        results.append(record)
        write_json(
            args.output / "report.json",
            dict(
                description=__doc__,
                results=results,
                config=str(config_path),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                scope="nominal scale, two stable support faces, zero yaw, bounded candidate search",
                success_definition="scripted lift >=10cm; no table contact; positive hand contact; "
                "within 10cm of initial object +15cm; continuous >=2s",
                not_paper_or_learned_policy_success=True,
            ),
        )


if __name__ == "__main__":
    main()
