"""Plot measured per-physics-step wrist motion and constraint reaction torques."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from boya_blind_grasp.datasets import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    peak = report["results"]["baseline_4ms_a"]
    world = peak["world"]
    axis = report["wrist_constraints_at_capture"]["joints"].index(peak["joint"])
    bounds = np.rad2deg(report["wrist_constraints_at_capture"]["position_limits_rad"][axis])
    font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False})
    fig, axes = plt.subplots(4, 1, figsize=(11, 12), sharex=True)
    colors = {"baseline_4ms_a": "#c94b48", "stop_2ms": "#2676b8", "damping_0p1": "#d29b21"}
    labels = {
        "baseline_4ms_a": "原 4 ms 限位",
        "stop_2ms": "新 2 ms 限位",
        "damping_0p1": "仅增加阻尼至 0.1",
    }
    for name, color in colors.items():
        with np.load(args.report.parent / f"{name}.npz", allow_pickle=False) as data:
            names = list(data["names"])
            values = data["trace"][:, world, axis]
        t = (np.arange(len(values)) + 1) * report["physics_dt"] * 1000

        def column(key):
            return values[:, names.index(key)]

        axes[0].plot(t, np.rad2deg(column("q_after")), color=color, label=labels[name])
        axes[1].plot(t, column("velocity_after"), color=color)
        if name == "baseline_4ms_a":
            axes[0].plot(t, np.rad2deg(column("command")), "--", color="#555555", label="位置指令")
        if name in ("baseline_4ms_a", "stop_2ms"):
            ax = axes[2 if name == "baseline_4ms_a" else 3]
            ax.plot(t, column("limit_torque"), color=color, label="腕部限位反力矩")
            ax.plot(
                t,
                column("constraint_torque") - column("limit_torque"),
                color="#55834e",
                label="其余接触/约束力矩",
            )
            ax.plot(
                t, column("actuator_torque"), color="#666666", linestyle="--", label="执行器力矩"
            )
            ax.legend(loc="upper right", ncol=3, fontsize=9)
    axes[0].axhline(bounds[0], color="#96302e", linestyle=":", label="硬件描述下限")
    axes[0].axhspan(bounds[0], bounds[0] + 2, color="#888888", alpha=0.1)
    axes[0].legend(loc="lower right", ncol=2, fontsize=9)
    for ax, label in zip(
        axes,
        ("实际角度 (°)", "实际角速度 (rad/s)", "4 ms 力矩 (N·m)", "2 ms 力矩 (N·m)"),
        strict=True,
    ):
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("故障策略周期内时间 (ms)，物理步长仍为 1 ms")
    fig.suptitle(f"同一完整初态与动作：world {world} / {peak['joint']} 腕部动力学对照", fontsize=16)
    fig.text(
        0.5,
        0.012,
        "逐物理步实测，未裁剪关节状态；限位反力属于数值约束，不是测得的硬件电机能力。\n"
        "GPU 接触重放存在浮点分歧，完整重复误差保留在报告中。本图不是抓取成功演示。",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150, facecolor="white")
    fig.savefig(args.output.with_suffix(".pdf"))
    plt.close(fig)
    args.output.with_suffix(".json").write_text(
        json.dumps(
            {
                "report_sha256": sha256(args.report),
                "script_sha256": sha256(Path(__file__)),
                "image_sha256": sha256(args.output),
                "world": world,
                "joint": peak["joint"],
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
