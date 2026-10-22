"""Plot the controlled inertia comparison inspired by local CanonDex code."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False})
    fig, axes = plt.subplots(3, 1, figsize=(11, 10))
    cases = {
        "current_2ms_a": ("当前模型：2 ms、惯量 0", "#c54b46"),
        "canondex_armature_2ms": ("仅加 CanonDex 惯量：2 ms、2e-4", "#2679af"),
        "canondex_armature_4ms": ("惯量 2e-4，限位回到 4 ms", "#3c8f62"),
    }
    for case, (label, color) in cases.items():
        with np.load(args.report.parent / f"{case}.npz", allow_pickle=False) as data:
            values = data["trace"][:, 11, 1]
            names = list(data["names"])
        t = (np.arange(len(values)) + 1) * report["physics_dt"] * 1000
        axes[0].plot(t, np.rad2deg(values[:, names.index("q_after")]), label=label, color=color)
        axes[1].plot(t, values[:, names.index("velocity_after")], color=color)
    axes[0].axhline(-15, color="#555555", linestyle=":", label="硬件描述下限")
    axes[0].set_ylabel("world 11 / FAJ1 角度 (°)")
    axes[0].legend(fontsize=9)
    axes[1].set_ylabel("world 11 / FAJ1 速度 (rad/s)")
    axes[1].set_xlabel("同一故障初态后的时间 (ms)，物理步长仍为 1 ms")
    shown = (
        "current_2ms_a", "canondex_armature_2ms", "recorded_wrist_pd",
        "armature_recorded_wrist_pd", "armature_recorded_hand_pd",
    )
    labels = ("当前模型", "仅加惯量", "仅换腕部 PD", "惯量＋腕部 PD", "惯量＋整手 PD")
    heights = [report["results"][case]["maximum_absolute_velocity_rad_s"] for case in shown]
    bars = axes[2].bar(
        labels, heights, color=["#c54b46", "#2679af", "#c69a39", "#7c70ac", "#6e8d63"]
    )
    axes[2].bar_label(bars, fmt="%.2f", padding=3)
    axes[2].axhline(3.14, color="#555555", linestyle="--", label="硬件描述 3.14 rad/s")
    axes[2].set_ylim(0, max(heights) * 1.17)
    axes[2].set_ylabel("全部 64 worlds / 两腕\n速度绝对值最大值 (rad/s)")
    axes[2].legend(fontsize=9)
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.suptitle("CanonDex 参考后的受控诊断：惯量有影响，整体现有尖峰仍未消除", fontsize=15)
    fig.text(
        0.5, 0.015,
        "同一保存状态和动作，未固定两腕、未裁剪 qpos；仅为 84 ms 诊断分支。\n"
        "PD 是历史 CanonDex 轨迹的仿真配置，不是实机标定；默认模型尚未改动。",
        ha="center", fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=140, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
