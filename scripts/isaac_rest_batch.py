"""Six independent source-box/object rest controls in one native Isaac scene.

Imported after AppLauncher by compare_canondex_object_support.py --matched.
"""

import time
from pathlib import Path


def run_batched(
    args,
    sim,
    robot,
    cases,
    bodies,
    views,
    translation,
    report,
    started,
    measure,
    digest,
    write_json,
):
    import importlib.util
    import json
    import sys
    import tomllib

    import numpy as np
    import torch
    from canondex.scene.runtime import forward_scene

    policy_path = Path(__file__).resolve().parents[1] / "src/boya_blind_grasp/settling.py"
    spec = importlib.util.spec_from_file_location("_boya_pose_gate", policy_path)
    policy = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = policy
    spec.loader.exec_module(policy)
    config_path = policy_path.parents[2] / "configs/reproduction.toml"
    task = tomllib.loads(config_path.read_text())["task"]
    settings = policy.Settling.from_task(task)
    assert settings.mode == "pose_window_v1"
    dt = sim.get_physics_dt()
    n = len(cases)
    offsets = translation + np.arange(n)[:, None] * np.array([2.0, 0, 0])
    poses = []
    accelerations = []
    for i, case in enumerate(cases):
        pose = np.array(case["initial_qpos"], copy=True)
        pose[:3] += offsets[i]
        poses.append(pose[[0, 1, 2, 4, 5, 6, 3]])
        np.testing.assert_allclose(case["gravity"][:2], 0.0, atol=1e-12)
        accelerations.append(-float(case["gravity"][2]))
        force = np.array([[[0.0, 0.0, -accelerations[-1] * float(case["mass"])]]], dtype=np.float32)
        body = bodies[str(case["world"])]
        body.permanent_wrench_composer.add_forces_and_torques_index(
            forces=torch.tensor(force, device=body.device), is_global=True
        )
    poses = np.asarray(poses)

    def initialize(airborne=False):
        for i, case in enumerate(cases):
            body = bodies[str(case["world"])]
            pose = poses[i].copy()
            if airborne:
                pose[2] += 10.0
            body.write_root_link_pose_to_sim_index(
                root_pose=torch.tensor(pose[None], dtype=torch.float32, device=body.device)
            )
            body.write_root_link_velocity_to_sim_index(
                root_velocity=torch.zeros((1, 6), device=body.device)
            )
        forward_scene(sim)
        for body in bodies.values():
            body.update(dt)

    def capture():
        rows = []
        for case in cases:
            body = bodies[str(case["world"])]
            p = body.data.root_link_pose_w.torch[0].detach().cpu().numpy().copy()
            v = body.data.root_link_vel_w.torch[0].detach().cpu().numpy().copy()
            rows.append(np.r_[p[:3], p[6], p[3:6], v])
        return np.asarray(rows)

    def advance():
        robot.write_data_to_sim()
        for body in bodies.values():
            body.write_data_to_sim()
        sim.step(render=False)
        robot.update(dt)
        for body in bodies.values():
            body.update(dt)

    initialize(airborne=True)
    calibration = []
    for _ in range(round(0.1 / dt)):
        advance()
        calibration.append(capture())
    calibration = np.asarray(calibration)
    expected = -np.arange(1, len(calibration) + 1)[:, None] * dt * np.asarray(accelerations)[None]
    np.savez_compressed(args.output / "batch_freefall.npz", states=calibration)
    # This diagnoses an unlocked, gravity-driven body. At 1 ms the native
    # velocity has a small bias (~2e-5 m/s over 0.1 s); retain every sample and
    # gate acceleration to 0.001 m/s² rather than assuming bitwise Euler parity.
    measured_g = -calibration[-1, :, 9] / (len(calibration) * dt)
    np.testing.assert_allclose(measured_g, accelerations, atol=0.001, rtol=0)
    np.testing.assert_allclose(calibration[..., 7:9], 0.0, atol=2e-5, rtol=0)
    initialize()
    steps = round(args.seconds / dt)
    states = np.empty((steps + 1, n, 13))
    counts = np.zeros((steps, n, 2), dtype=np.int32)
    forces = np.zeros((steps, n))
    states[0] = capture()
    for i, case in enumerate(cases):
        np.testing.assert_allclose(states[0, i, :3], poses[i, :3], atol=5e-7, rtol=0)
        np.testing.assert_allclose(states[0, i, 7:], 0.0, atol=1e-8, rtol=0)
        if abs(float(states[0, i, 3:7] @ case["initial_qpos"][3:])) < 1 - 2e-6:
            raise RuntimeError("Source rotation was not preserved")
    reference = states[0, :, :7].copy()
    consecutive = np.zeros(n, dtype=int)
    accepted = np.full(n, -1, dtype=int)
    required = int(np.ceil(settings.hold / dt))
    floor_count = len(report["floor_contact_view_targets"])
    centers = np.array([c["table_position"][:2] for c in cases]) + offsets[:, :2]
    half = np.array([c["table_halfsize"][:2] for c in cases])
    tops = (
        np.array([c["table_position"][2] + c["table_halfsize"][2] for c in cases]) + offsets[:, 2]
    )
    measured = time.perf_counter()
    for step in range(steps):
        advance()
        states[step + 1] = capture()
        current = states[step + 1, :, :7]
        good = policy.within_pose_window(current, reference, settings)
        good &= (current[:, 2] >= tops) & (np.abs(current[:, :2] - centers) <= half).all(-1)
        reference[~good] = current[~good]
        consecutive = np.where(good, consecutive + 1, 0)
        newly = (accepted < 0) & (consecutive >= required) & ((step + 1) * dt >= settings.minimum)
        accepted[newly] = step + 1
        for i, case in enumerate(cases):
            view = views[str(case["world"])]
            raw = view.get_contact_data(dt=dt)[4].numpy()
            if raw.sum() >= 4096:
                raise RuntimeError("Native contact buffer full")
            counts[step, i] = [raw[:, :floor_count].sum(), raw[:, floor_count:].sum()]
            forces[step, i] = view.get_contact_force_matrix(dt=dt).numpy()[0, :floor_count, 2].sum()
            if counts[step, i, 1]:
                raise RuntimeError("Robot contact in rest comparison")
        if (step + 1) % 1000 == 0:
            print(
                "CANONDEX_SUPPORT "
                + json.dumps(
                    dict(
                        progress_step=step + 1,
                        total_steps=steps,
                        pose_accepted=int((accepted >= 0).sum()),
                        batched_objects=n,
                    )
                ),
                flush=True,
            )
    elapsed = time.perf_counter() - measured
    if not np.isfinite(states).all():
        raise RuntimeError("Nonfinite native states")
    report.update(
        complete=True,
        matched_conditions=True,
        measurement_wall_s=elapsed,
        simulated_seconds=args.seconds,
        physics_steps=steps + len(calibration),
        measured_object_steps=steps * n,
        explicit_scene_steps=steps + len(calibration),
        per_case_translations_m=offsets.tolist(),
        uniform_position_translation_m=None,
        gravity=[0.0, 0.0, 0.0],
        downward_acceleration_equivalent_m_s2=accelerations,
        support="source 1.4 x 1.4 x .6 box per object; translated source floor",
        reset_acceptance=settings.__dict__,
        policy_sha256=digest(policy_path),
        batch_script_sha256=digest(__file__),
        native_runtime_type=type(sim).__module__,
        freefall_max_vertical_velocity_error_m_s=float(
            np.abs(calibration[..., 9] - expected).max()
        ),
        freefall_measured_acceleration_m_s2=measured_g.tolist(),
        freefall_acceleration_tolerance_m_s2=0.001,
        wall_s=time.perf_counter() - started,
        limitations=[
            "Native convex cooking/compound representation differs from MuJoCo hull",
            "Only sliding friction coefficient/combine convention is matched",
            "Native contact-force magnitudes remain uncertified",
            "Six remote objects in one full arm scene; no 4096-world throughput claim",
            "This is object rest, not grasp execution or learning",
        ],
    )
    for i, case in enumerate(cases):
        name = str(case["world"])
        filename = args.output / f"world{name}.npz"
        np.savez_compressed(
            filename, states=states[:, i], contacts=counts[:, i], floor_force_z_N=forces[:, i]
        )
        row = dict(
            world=case["world"],
            object_id=case["object_id"],
            scale=case["scale"],
            trajectory=filename.name,
            trajectory_sha256=digest(filename),
            pose_window_accepted=bool(accepted[i] >= 0),
            pose_window_acceptance_s=float(accepted[i] * dt) if accepted[i] >= 0 else None,
            robot_contact_samples=int(counts[:, i, 1].sum()),
            last_second_steps_without_floor_contacts=int(
                (counts[-round(1 / dt) :, i, 0] == 0).sum()
            ),
            last_second_mean_signed_floor_force_z_N=float(forces[-round(1 / dt) :, i].mean()),
            **measure(states[:, i], dt),
        )
        report["cases"].append(row)
        print("CANONDEX_SUPPORT " + json.dumps(row), flush=True)
    write_json(args.output / "report.json", report)
