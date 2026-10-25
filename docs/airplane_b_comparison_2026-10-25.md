# 飞机 B 修复前后录像

2026-10-25。按用户要求展示改善明显的飞机样本。选用 YCB
`072-b_toy_airplane`（机翼部件）、尺度 0.8、seed 0、world 314。
从 251 个飞机世界中，按完整 5 s 最大位移减少量选择；这是展示样本，非总体成功率。

两条真实 4096-world reset 记录的全部初始对象位姿、速度和变体索引逐元素相同，
配置文件仅有 `simulation.warp_collision_kernel` 缺字段的 legacy 到 support_v1 的差异。
这里单独展示碰撞修复，保留旧 mesh_frame 初始姿态；最新 verified_support 配置的
初始支撑姿态恢复是另一项变更，见 `object_rest_recovery_2026-10-25.md`。

| 指标 | legacy | support_v1 |
| --- | ---: | ---: |
| 完整 5 s 相对初始位置最大位移 | 36.502864 mm | 2.130000 mm |
| 完整 5 s 相对初始朝向最大转角 | 8.825670° | 4.638650° |
| 最后 1 s 相对该秒起点最大位移 | 6.857230 mm | <0.001 mm |
| 最后 1 s 相对该秒起点最大转角 | 1.368872° | 0.00000452° |
| 机器人或其他世界对象接触子步 | 0 | 0 |

修复后前段发生自然落稳调整，从 1 s 到 5 s 的保存位置没有可辨变化。
原始位置为 float32，不能把记录值不变解释为数学意义上的绝对静止。

录像用保存的 1 ms 实测位姿重绘，没有重新求解动力学。两侧同一固定镜头、同一尺度，
位移未放大，桌面可视网格每格 1 cm；仅显示记录中的对象和桌面。
机器人完整运动未保存，因此不渲染机器人。视频 151 帧、30 fps，显示 0–5 s；
动图由视频转换为 15 fps，仅用于预览。

输入：

- `runs/initial_object_motion_4096_20261023/`
- `runs/remaining_reset_trace_support_4096_20261024/`

输出目录：`runs/airplane_b_comparison_20261025/`。
`comparison.mp4` 为原速视频，`comparison.gif` 为循环预览，`comparison.png` 为 5 s 对照帧，
`initial.png` 为初始帧，`recorded_motion.npz` 保留选定世界的两条原始位姿/速度及接触计数，
`report.json` 保留来源、配置哈希和指标。

```bash
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 .venv/bin/python \
  scripts/render_object_rest_comparison.py \
  --before runs/initial_object_motion_4096_20261023 \
  --after runs/remaining_reset_trace_support_4096_20261024 \
  --world 314 --output runs/FRESH_AIRPLANE_B_COMPARISON
```

静态检查通过，MP4 完整解码检查通过，预览已人工核查。此次只新增可视化，未改生产物理参数，
未运行训练。产物哈希见 `references/airplane_b_comparison_2026-10-25.json`。
