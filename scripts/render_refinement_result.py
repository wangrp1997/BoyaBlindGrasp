"""Show representative successes and the candidate's worst validation pose."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from render_landmark_correspondence import HandView

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.retargeting import BoyaHandGeometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams.update(
        {"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False, "font.size": 11}
    )
    report = json.loads(args.report.read_text())
    arrays = np.load(args.report.with_suffix(".npz"), allow_pickle=False)
    original = np.load(args.report.parent / "comparison.npz", allow_pickle=False)
    indices = arrays["original_indices"]
    rows = report["rows"]["collision"]
    validation = [j for j, r in enumerate(rows) if r["split"] == "validation"]
    worst = max(validation, key=lambda j: rows[j].get("self_penetration_m", -1))
    examples = [
        ("拇指/中指反例", int(np.where(indices == 50)[0][0])),
        ("无名指/小指反例", int(np.where(indices == 337)[0][0])),
        ("碰撞项候选最差验证样本", worst),
    ]
    geometry = BoyaHandGeometry()
    view = HandView(geometry)
    labels = {
        "position": "原 Position + 离线自由根",
        "continuity": "只加关节连续性项",
        "collision": "只加凸包距离项",
    }
    fig, axes = plt.subplots(3, 4, figsize=(19, 14))
    try:
        fig.suptitle("同一几何、同一关节约束：离线目标函数对照", fontsize=21, y=0.985)
        for row, (reason, j) in enumerate(examples):
            record = rows[j]
            i = int(indices[j])
            raw = geometry.targets(original["human"][i], normalization="uniform")
            ax = axes[row, 0]
            view.frame(ax)
            view.skeleton(ax, raw)
            ax.set_title("真实人手｜" + reason, fontsize=11)
            ax.text(
                0.02,
                0.01,
                f"{record['subject']} / frame {record['frame']}\n原样本索引 {i}",
                transform=ax.transAxes,
                fontsize=8,
            )
            for column, name in enumerate(arrays["variants"], 1):
                name = str(name)
                ax = axes[row, column]
                q = arrays["postures"][column - 1, j]
                view.frame(ax, q)
                transform = arrays["root_transforms"][column - 1, j]
                local = (raw - transform[:3, 3]) @ transform[:3, :3]
                view.skeleton(ax, local, color="#e3a020", alpha=0.8, dashed=True)
                ax.set_title(labels[name], fontsize=11)
                value = report["rows"][name][j]
                state = "收敛" if value["converged"] else "预算耗尽"
                ax.text(
                    0.02,
                    0.01,
                    f"凸包相交 {value['self_penetration_m'] * 1000:.2f} mm\n"
                    f"开口 MAE {value['source_aperture_mae']:.3f} | {state}",
                    transform=ax.transAxes,
                    fontsize=9,
                    bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none"},
                )
        fig.text(
            0.5,
            0.025,
            "金色虚线为转换到各自掌坐标的人手目标。前两行用于定位已知反例，末行展示候选最差验证样本。\n"
            "碰撞项只用于离线 Boya 姿态适配；保持真实限位与 mimic。"
            "图示为运动学诊断，不是物理抓取或学习结果。",
            ha="center",
            fontsize=11,
            linespacing=1.5,
        )
        fig.subplots_adjust(left=0.025, right=0.98, top=0.93, bottom=0.08, hspace=0.16, wspace=0.06)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=150, facecolor="white")
    finally:
        view.close()
        plt.close(fig)
    args.output.with_suffix(".json").write_text(
        json.dumps(
            {
                "examples": [
                    {"reason": why, "audit_index": j, "original_index": int(indices[j])}
                    for why, j in examples
                ],
                "image_sha256": sha256(args.output),
                "report_sha256": sha256(args.report),
                "script_sha256": sha256(Path(__file__)),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
