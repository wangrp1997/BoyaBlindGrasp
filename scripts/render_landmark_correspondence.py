"""Render measured DexYCB landmarks and actual CAD with an explicit mapping.

Uses numerical plotting and MuJoCo rendering, never synthesized hand imagery.
The panels identify coordinate transformations, sample selection and remaining
semantic uncertainty. Imposed postures are not physical grasp results.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from matplotlib import font_manager

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.landmarks import PALM_ANCHORS, SKELETON_EDGES, rigid_alignment
from boya_blind_grasp.retargeting import BoyaHandGeometry
from boya_blind_grasp.visualization import render_option

COLORS = ("#d24c54", "#cb8c00", "#27936d", "#4283cc", "#9760c5")
LABELS = {
    "fixed_wrist": "固定根：wrist 对应 palm",
    "mcp_translation": "四指 MCP 中心平移对齐",
    "mcp_rigid": "四指 MCP 刚体对齐",
    "free_root": "离线手根六自由度优化",
}


class HandView:
    def __init__(self, geometry):
        self.geometry = geometry
        hand = set(geometry.index.contact_bodies)
        for i in range(geometry.model.ngeom):
            if int(geometry.model.geom_bodyid[i]) not in hand:
                geometry.model.geom_rgba[i, 3] = 0
        geometry.forward(geometry.neutral)
        self.palm = geometry.data.xpos[geometry.body_ids[0]].copy()
        self.rotation = geometry.data.xmat[geometry.body_ids[0]].reshape(3, 3).copy()
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = self.palm + self.rotation @ [0, 0.015, 0.105]
        self.camera.distance, self.camera.azimuth, self.camera.elevation = 0.45, 225, 60
        self.option = render_option()
        self.renderer = mujoco.Renderer(geometry.model, height=720, width=720)
        self.renderer.update_scene(geometry.data, camera=self.camera, scene_option=self.option)
        self.gl = mujoco.mjv_averageCamera(
            self.renderer.scene.camera[0], self.renderer.scene.camera[1]
        )

    def close(self):
        self.renderer.close()

    def project(self, points):
        world = np.asarray(points) @ self.rotation.T + self.palm
        forward, up = np.asarray(self.gl.forward), np.asarray(self.gl.up)
        right = np.cross(forward, up)
        relative = world - np.asarray(self.gl.pos)
        depth = relative @ forward
        height = self.gl.frustum_top - self.gl.frustum_bottom
        x = (relative @ right) * self.gl.frustum_near / depth
        y = (relative @ up) * self.gl.frustum_near / depth
        return np.column_stack(
            (
                720 * (0.5 + (x - self.gl.frustum_center) / height),
                720 * (self.gl.frustum_top - y) / height,
            )
        )

    def frame(self, ax, posture=None):
        if posture is not None:
            self.geometry.forward(posture)
            self.renderer.update_scene(
                self.geometry.data, camera=self.camera, scene_option=self.option
            )
            ax.imshow(self.renderer.render())
        else:
            ax.set_facecolor("#f3f6fa")
        ax.set_xlim(0, 720)
        ax.set_ylim(720, 0)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    def skeleton(self, ax, points, *, numbered=False, color=None, alpha=1.0, dashed=False):
        pixels = self.project(points)
        for a, b in SKELETON_EDGES:
            c = color or COLORS[(max(a, b) - 1) // 4]
            ax.plot(
                *pixels[[a, b]].T,
                color=c,
                lw=2.0,
                alpha=alpha,
                linestyle="--" if dashed else "-",
                zorder=5,
            )
        for i, xy in enumerate(pixels):
            c = color or (COLORS[(i - 1) // 4] if i else "#27394b")
            ax.scatter(
                *xy,
                s=34 if numbered else 12,
                facecolors="white",
                edgecolors=c,
                linewidths=1.5,
                zorder=6,
                alpha=alpha,
            )
            if numbered:
                offset = (7, -7) if i % 4 in (0, 1) else (7, 2)
                ax.annotate(
                    str(i),
                    xy,
                    xytext=offset,
                    textcoords="offset points",
                    fontsize=9,
                    color=c,
                    weight="bold",
                    zorder=7,
                    bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 0.3},
                )

    def axes(self, ax):
        points = self.project(np.vstack((np.zeros(3), np.eye(3) * 0.025)))
        for i, (label, color) in enumerate(zip("XYZ", ("#d34845", "#27936d", "#4283cc")), 1):
            ax.annotate(
                "",
                points[i],
                points[0],
                arrowprops={"arrowstyle": "->", "color": color, "lw": 1.8},
                zorder=10,
            )
            ax.text(*points[i], label, color=color, fontsize=10, weight="bold", zorder=10)

    def ruler(self, ax):
        points = self.project(np.array([[-0.075, 0, 0.02], [-0.025, 0, 0.02]]))
        ax.plot(*points.T, color="#607084", lw=2.5)
        ax.text(
            *points.mean(axis=0) + [0, 20],
            "50 mm（该深度）",
            fontsize=8,
            color="#607084",
            ha="center",
        )


def straightness(points):
    values = []
    for start in (5, 9, 13, 17):
        bones = np.diff(points[start : start + 4], axis=0)
        bones /= np.linalg.norm(bones, axis=1, keepdims=True)
        values.extend(np.sum(bones[:-1] * bones[1:], axis=1))
    return float(np.mean(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--input", type=Path, default=Path("runs/retargeting_2026-10-22/comparison.npz")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams.update(
        {
            "font.family": "Noto Sans CJK JP",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "font.size": 11,
        }
    )
    report = json.loads(args.report.read_text())
    original = np.load(args.input, allow_pickle=False)
    arrays = np.load(args.report.with_suffix(".npz"), allow_pickle=False)
    records = json.loads(str(original["records"]))
    geometry = BoyaHandGeometry()
    fits = [i for i, row in enumerate(records) if row["split"] == "fit"]
    specimen = max(fits, key=lambda i: straightness(original["human"][i]))
    human = geometry.targets(original["human"][specimen], normalization="uniform", scale=1.0)
    neutral = geometry.neutral_points.copy()
    rotation, translation = rigid_alignment(human[PALM_ANCHORS], neutral[PALM_ANCHORS])
    aligned = human @ rotation.T + translation
    view = HandView(geometry)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig, axes = plt.subplots(2, 2, figsize=(18, 15))
        fig.patch.set_facecolor("white")
        fig.suptitle(
            "DexYCB 人手 → Boya V3.2：当前关键点对应与结构差异", fontsize=22, weight="bold", y=0.985
        )
        ax = axes[0, 0]
        view.frame(ax)
        view.skeleton(ax, human, numbered=True)
        view.ruler(ax)
        ax.set_title("A 真实人手 21 点标注｜仅刚体转到掌坐标，比例 1.0", fontsize=13, pad=12)
        ax.text(
            0.02,
            0.03,
            f"{records[specimen]['subject']} / frame {records[specimen]['frame']}\n"
            "按源四指最伸直选择；未按重定向效果挑选",
            transform=ax.transAxes,
            fontsize=9,
            va="bottom",
        )

        ax = axes[0, 1]
        view.frame(ax, geometry.neutral)
        view.skeleton(ax, neutral, numbered=True)
        extra = np.array(
            [
                report["structure"]["points_palm_m"][f + "base"]
                for f in ("th", "ff", "mf", "rf", "lf")
            ]
        )
        pixels = view.project(extra)
        ax.scatter(*pixels.T, marker="D", s=40, color="#ff8b22", edgecolors="white", zorder=8)
        for name, xy in zip(("THJ4", "FFJ4", "MFJ4", "RFJ4", "LFJ4"), pixels, strict=True):
            ax.annotate(
                name,
                xy,
                xytext=(-4, 13),
                textcoords="offset points",
                fontsize=8,
                color="#ff8b22",
                ha="right",
                zorder=9,
                bbox={"facecolor": "#18202b", "alpha": 0.7, "edgecolor": "none", "pad": 0.6},
            )
        view.axes(ax)
        ax.set_title("B 实际 Boya CAD｜中立位，编号为当前 body 原点", fontsize=13, pad=12)
        ax.text(
            0.02,
            0.02,
            "橙色菱形：21 点骨架省略的 base 关节\n数字是对应编号，不表示已完成解剖标定",
            transform=ax.transAxes,
            fontsize=9,
            color="#39495a",
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
        )

        ax = axes[1, 0]
        view.frame(ax, geometry.neutral)
        view.skeleton(ax, aligned, color="#e3a020", alpha=0.95, dashed=True)
        view.skeleton(ax, neutral, alpha=0.45)
        roots = view.project(np.array([neutral[0], aligned[0]]))
        ax.plot(*roots.T, "--", color="#cf3b44", lw=2, zorder=10)
        ax.annotate(
            "Boya palm = 0",
            roots[0],
            xytext=(0.64, 0.22),
            textcoords="axes fraction",
            arrowprops={"arrowstyle": "->", "color": "#cf3b44"},
            color="#cf3b44",
            fontsize=10,
            bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none"},
        )
        ax.annotate(
            "对齐后的人手 wrist = 0",
            roots[1],
            xytext=(0.02, 0.38),
            textcoords="axes fraction",
            arrowprops={"arrowstyle": "->", "color": "#cf3b44"},
            color="#cf3b44",
            fontsize=10,
            bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none"},
        )
        ax.set_title("C 只用四指 MCP 刚体对齐｜金色虚线为原人手", fontsize=13, pad=12)
        ax.text(
            0.02,
            0.02,
            f"此样本两根原点相距 {np.linalg.norm(aligned[0]) * 1000:.1f} mm\n"
            "保持比例与指尖相对距离；没有进行姿态拟合",
            transform=ax.transAxes,
            fontsize=10,
            bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none"},
        )
        side = ax.inset_axes([0.64, 0.47, 0.32, 0.45])
        center = neutral[PALM_ANCHORS].mean(axis=0)
        for point, label, color in (
            (np.zeros(3), "palm", "#4283cc"),
            (aligned[0], "wrist", "#d24c54"),
        ):
            line = np.array([point, center])[:, [1, 2]] * 1000
            side.plot(*line.T, color=color, lw=1.2)
            side.scatter(*(point[[1, 2]] * 1000), color=color, s=18)
            side.annotate(
                label,
                point[[1, 2]] * 1000,
                xytext=(3, 5),
                textcoords="offset points",
                fontsize=8,
                color=color,
            )
        side.set_title("侧投影：Y–Z（mm）", fontsize=8)
        side.set_xlabel("Y", fontsize=8)
        side.set_ylabel("Z", fontsize=8)
        side.tick_params(labelsize=7)
        side.grid(alpha=0.2)

        ax = axes[1, 1]
        ax.axis("off")
        ax.set_title("D 当前代码对应表（拇指名称沿用 DexYCB 原定义）", fontsize=13, pad=12)
        table = ax.table(
            cellText=[
                [r["index"], r["human_toolkit_name"], r["robot_body_origin"]]
                for r in report["structure"]["mapping"]
            ],
            colLabels=["编号", "DexYCB 关键点", "Boya body 原点"],
            cellLoc="left",
            colLoc="left",
            bbox=[0.02, 0.18, 0.96, 0.80],
            colWidths=[0.12, 0.47, 0.41],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        for (row, col), cell in table.get_celld().items():
            cell.set_edgecolor("#dce3ec")
            if row == 0:
                cell.set_facecolor("#e7eef7")
                cell.set_text_props(weight="bold")
            elif (row - 1) in (0, 1, 2, 3, 4):
                cell.set_facecolor("#fff2e4")
        ax.text(
            0.02,
            0.13,
            "Position 实际拟合 15 点：每指 middle / distal / tip。\n"
            "wrist 与 MCP 不直接进入该位置损失。",
            transform=ax.transAxes,
            fontsize=10,
            va="top",
        )
        ax.text(
            0.02,
            0.04,
            "需要核查：wrist↔palm 的参考语义、拇指对应与指腹参考点。",
            transform=ax.transAxes,
            fontsize=10,
            color="#b9473c",
            va="top",
        )
        fig.text(
            0.5,
            0.025,
            "结构核查：拇指 base→proximal = 31.0 mm，沿 THJ4 轴，原点不随该轴平移；"
            "四指约 18.15 mm 偏移，侧摆两端 MCP 对应点相差 9.32 mm。\n"
            "同色 / 同号仅表示当前代码对应；未改变硬件限位、mimic 或运行时两腕。"
            "图示为运动学诊断，不是抓取结果。",
            ha="center",
            fontsize=11,
            linespacing=1.6,
        )
        fig.subplots_adjust(left=0.035, right=0.97, top=0.94, bottom=0.09, hspace=0.13, wspace=0.12)
        fig.savefig(args.output, dpi=160, facecolor="white")
        pdf = args.report.parent / "landmark_correspondence.pdf"
        fig.savefig(pdf, facecolor="white")
        plt.close(fig)

        indices = arrays["original_indices"]
        validation = [j for j, i in enumerate(indices) if records[i]["split"] == "validation"]
        open_index = max(validation, key=lambda j: straightness(original["human"][indices[j]]))
        closed_index = min(validation, key=lambda j: straightness(original["human"][indices[j]]))
        worst_index = max(
            validation, key=lambda j: report["rows"]["fixed_wrist"][j].get("self_penetration_m", -1)
        )
        worst_free_index = max(
            validation,
            key=lambda j: report["rows"]["free_root"][j].get("self_penetration_m", -1),
        )
        examples = [
            ("源四指最伸直", open_index),
            ("源四指最弯曲", closed_index),
            ("固定根最深相交", worst_index),
            ("自由根最深相交", worst_free_index),
        ]
        fig, axes = plt.subplots(len(examples), 5, figsize=(22, 17))
        fig.suptitle(
            "同一人手、同一比例 1.0、同一 Position 损失：手根处理对照", fontsize=21, y=0.985
        )
        for row, (reason, j) in enumerate(examples):
            i = indices[j]
            raw = geometry.targets(original["human"][i], normalization="uniform", scale=1.0)
            ax = axes[row, 0]
            view.frame(ax)
            view.skeleton(ax, raw)
            ax.set_title(f"真实源骨架｜{reason}", fontsize=11)
            ax.text(
                0.02,
                0.01,
                f"subject-09 / frame {records[i]['frame']}\n{records[i]['clip'].split('/')[-1]}",
                transform=ax.transAxes,
                fontsize=8,
            )
            for column, condition in enumerate(arrays["conditions"], 1):
                ax = axes[row, column]
                posture = arrays["postures"][column - 1, j]
                view.frame(ax, posture if np.isfinite(posture).all() else geometry.neutral)
                target = arrays["targets"][column - 1, j]
                if np.isfinite(target).all():
                    view.skeleton(ax, target, color="#e3a020", alpha=0.85, dashed=True)
                info = report["rows"][str(condition)][j]
                ax.set_title(LABELS[str(condition)], fontsize=11)
                if not info.get("failure"):
                    state = "收敛" if info["converged"] else "预算耗尽"
                    text = (
                        f"凸包相交 {info['self_penetration_m'] * 1000:.1f} mm\n"
                        f"开口偏差 {info['source_aperture_bias']:+.2f} | {state}"
                    )
                else:
                    text = "求解失败"
                ax.text(
                    0.02,
                    0.01,
                    text,
                    transform=ax.transAxes,
                    fontsize=8,
                    bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none"},
                )
        fig.text(
            0.5,
            0.025,
            "每个 CAD 视图均固定在机器人掌坐标，金色虚线为转换到该坐标的人手目标。"
            "示例只供定位差异；完整统计见 75 帧报告。\n"
            "第三/四行分别按固定根/自由根最差样本选择，不能代表总体收益。"
            "凸包相交数值不等于真实 CAD 压入深度；未运行物理抓取。",
            ha="center",
            fontsize=10,
            linespacing=1.5,
        )
        fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.075, hspace=0.18, wspace=0.05)
        comparison = args.report.parent / "root_alignment_comparison.png"
        fig.savefig(comparison, dpi=145, facecolor="white")
        plt.close(fig)
        metadata = {
            "specimen_original_index": int(specimen),
            "specimen_record": records[specimen],
            "specimen_selection": "maximum four-finger source straightness in fit subjects 07/08",
            "specimen_root_offset_after_mcp_alignment_m": float(np.linalg.norm(aligned[0])),
            "examples": [
                {"reason": reason, "audit_index": int(j), "original_index": int(indices[j])}
                for reason, j in examples
            ],
            "main_image_sha256": sha256(args.output),
            "pdf_sha256": sha256(pdf),
            "comparison_sha256": sha256(comparison),
            "report_sha256": sha256(args.report),
            "renderer_script_sha256": sha256(Path(__file__)),
            "human_surface_generated": False,
            "physical_rollout": False,
        }
        args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(json.dumps(metadata, indent=2))
    finally:
        view.close()


if __name__ == "__main__":
    main()
