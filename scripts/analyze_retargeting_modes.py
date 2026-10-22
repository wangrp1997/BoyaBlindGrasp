"""Common-sample PCA sensitivity and real-CAD previews for the mode comparison."""

import argparse
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from compare_retargeting_modes import prior_geometry, summarize
from matplotlib import font_manager
from render_landmark_correspondence import HandView

from boya_blind_grasp.datasets import sha256
from boya_blind_grasp.networks import decode_action
from boya_blind_grasp.observations import PosturePrior
from boya_blind_grasp.retargeting import MODES, TIP_INDICES, BoyaHandGeometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    arrays = np.load(args.report.parent / "postures.npz", allow_pickle=False)
    source = np.load(report["protocol"]["input_path"], allow_pickle=False)
    chosen = report["choices_frozen_before_validation"]
    numbers = {mode: list(arrays["variants"]).index(chosen[mode]) for mode in MODES}
    rows = report["rows"]
    reference = rows[chosen["position"]]
    common = {
        split: [
            j
            for j, r in enumerate(reference)
            if r["split"] == split
            and all(rows[name][j].get("converged") for name in chosen.values())
        ]
        for split in ("fit", "validation")
    }
    geometry = BoyaHandGeometry()
    logits = torch.tensor(
        np.random.default_rng(0).normal(0, np.exp(-0.5), (256, 17)), dtype=torch.float64
    )
    probes = decode_action(logits, geometry.limits).numpy()[:, :16]
    pca = {}
    pure_tip_metrics = {}
    tip_pairs = np.array(list(itertools.combinations(TIP_INDICES, 2)))
    for mode, n in numbers.items():
        training = arrays["postures"][n, common["fit"]]
        held = arrays["postures"][n, common["validation"]]
        prior = PosturePrior.fit(training, 6, beta=0.5)
        mixed = prior.project(held)
        final = np.clip(mixed, *geometry.limits.T)
        pca[mode] = {
            "fit_frames": len(training),
            "validation_frames": len(held),
            "validation_mix_clip": prior_geometry(geometry, final),
            "validation_mixed_rmse_rad": float(np.sqrt(np.mean((final - held) ** 2))),
            "prescribed_gaussian_probe_mix_clip": prior_geometry(
                geometry, np.clip(prior.project(probes), *geometry.limits.T)
            ),
        }
        vector_errors, distance_errors = [], []
        for j in common["validation"]:
            raw = geometry.targets(
                source["human"][reference[j]["original_index"]],
                normalization=report["protocol"]["normalization"],
                scale=1,
            )
            transform = arrays["root_transforms"][n, j]
            local = (raw - transform[:3, 3]) @ transform[:3, :3]
            points = geometry.forward(arrays["postures"][n, j])
            actual = points[tip_pairs[:, 1]] - points[tip_pairs[:, 0]]
            expected = local[tip_pairs[:, 1]] - local[tip_pairs[:, 0]]
            vector_errors.append(float(np.sqrt(np.mean(np.sum((actual - expected) ** 2, axis=1)))))
            distance_errors.append(
                float(
                    np.sqrt(
                        np.mean(
                            (np.linalg.norm(actual, axis=1) - np.linalg.norm(expected, axis=1)) ** 2
                        )
                    )
                )
            )
        pure_tip_metrics[mode] = {
            "frames": len(vector_errors),
            "pairs_per_frame": 10,
            "includes_wrist": False,
            "vector_rmse_mean_m": float(np.mean(vector_errors)),
            "pairwise_distance_rmse_mean_m": float(np.mean(distance_errors)),
        }
    clips = sorted({reference[j]["clip"] for j in common["validation"]})
    per_clip = {
        clip: {
            mode: summarize([r for r in rows[name] if r["clip"] == clip])
            for mode, name in chosen.items()
        }
        for clip in clips
    }
    output = {
        "kind": "common-converged-source PCA sensitivity; no extra mode tuning",
        "report_sha256": sha256(args.report),
        "script_sha256": sha256(Path(__file__)),
        "choices": chosen,
        "common_indices": {
            split: [int(arrays["original_indices"][j]) for j in indices]
            for split, indices in common.items()
        },
        "pca": pca,
        "pure_tip_metrics": pure_tip_metrics,
        "per_validation_clip": per_clip,
        "formal_prior_approved": False,
        "physical_rollout": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False})
    # Two predefined collision cases and the worst selected-mode validation
    # tip-vector error, explicitly diagnostic selection rather than a benchmark.
    index_of = {int(i): j for j, i in enumerate(arrays["original_indices"])}
    worst = max(
        common["validation"],
        key=lambda j: max(rows[name][j]["tip_vector_rmse_m"] for name in chosen.values()),
    )
    examples = [
        ("已知拇指反例", index_of[50]),
        ("已知指根反例", index_of[337]),
        ("所选三模式中最大验证向量误差", worst),
    ]
    view = HandView(geometry)
    fig, axes = plt.subplots(3, 4, figsize=(18, 14))
    try:
        fig.suptitle("三模式同等适配：只按拟合集选权重，再查看验证集", fontsize=19, y=0.99)
        for row, (why, j) in enumerate(examples):
            record = reference[j]
            i = int(arrays["original_indices"][j])
            original = geometry.targets(source["human"][i], normalization="uniform", scale=1)
            raw = geometry.targets(
                source["human"][i], normalization=report["protocol"]["normalization"], scale=1
            )
            ax = axes[row, 0]
            view.frame(ax)
            view.skeleton(ax, original)
            ax.set_title("真实人手｜" + why, fontsize=10)
            ax.text(
                0.02,
                0.01,
                f"原索引 {i}｜{record['split']}\n{record['subject']}",
                transform=ax.transAxes,
                fontsize=8,
            )
            for column, mode in enumerate(MODES, 1):
                n, name = numbers[mode], chosen[mode]
                transform = arrays["root_transforms"][n, j]
                local = (raw - transform[:3, 3]) @ transform[:3, :3]
                ax = axes[row, column]
                view.frame(ax, arrays["postures"][n, j])
                view.skeleton(ax, local, color="#d59817", dashed=True, alpha=0.7)
                weight = report["protocol"]["variants"][name]["collision_weight"]
                ax.set_title(
                    f"{mode.title()}｜碰撞权重 {weight:g}",
                    fontsize=11,
                )
                value = rows[name][j]
                ax.text(
                    0.02,
                    0.01,
                    f"凸包深度 {value['self_penetration_m'] * 1000:.2f} mm\n"
                    f"开口 MAE {value['source_aperture_mae']:.3f}｜"
                    f"向量误差 {value['tip_vector_rmse_m'] * 1000:.1f} mm",
                    transform=ax.transAxes,
                    fontsize=9,
                    bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none"},
                )
        fig.text(
            0.5,
            0.025,
            "真实 CAD 与人手目标；统一比例 1.0、硬件限位、mimic 和求解预算。"
            "金色虚线转换到各模式的掌坐标。\n" + (
                "金色 0 点使用 MCP 中心派生的掌心代理，原人手腕点保留在左列；"
                if report["protocol"]["normalization"] == "uniform_palm"
                else ""
            )
            + "示例按已知反例及最大误差选取，只作诊断；不是物理抓取或学习性能。",
            ha="center",
            fontsize=11,
        )
        fig.subplots_adjust(
            left=0.025, right=0.985, top=0.94, bottom=0.08, hspace=0.12, wspace=0.04
        )
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.preview, dpi=140, facecolor="white")
    finally:
        view.close()
        plt.close(fig)
    output["preview"] = {
        "path": str(args.preview),
        "sha256": sha256(args.preview),
        "examples": [
            {"why": why, "original_index": int(arrays["original_indices"][j])}
            for why, j in examples
        ],
    }
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"common_pca": pca, "preview": str(args.preview)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
