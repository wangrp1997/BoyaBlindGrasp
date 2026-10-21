# BoyaBlindGrasp

This is an independent paper-based implementation, currently a simulation bootstrap.

- Read `docs/paper_notes.md`, `docs/assets.md`, and `docs/status.md` before changing task semantics.
- Palm control owns UR6 + FAJ3/FAJ1. The blind policy owns 16 independent finger coordinates.
- Student input is H=5 measured finger angles and errors against the post-limiter command.
  Never substitute raw network targets, arm state, object poses, or contact signals.
- Preserve source provenance and hashes. Imported simulation gains are not hardware calibration.
- Keep source workspaces read-only. Commit source changes and asset snapshots in this repository.
- Run `ruff check .`, `pytest`, and the relevant dynamics smoke check for behavioral changes.
- Label diagnostic closure separately from trained policy evaluation. Do not report paper
  reproduction success before PPO/online DAgger, datasets, and evaluation are implemented.

- Target the original paper environment, including its support surface and scene layout;
  replace only the robot model and necessary robot-specific mappings/control calibration.
- The current ROS table is a temporary robot asset diagnostic, not an accepted paper scene.
  Never replace unknown paper environment parameters with local ROS values and call them original.
- Read `docs/paper_environment.md` for public evidence and unresolved original scene parameters.
