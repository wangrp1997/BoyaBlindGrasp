# GPU0教师PPO短训练与真实轨迹demo

**展示更正：原四视图切换mesh后未刷新CPU几何缓存，部分物体显示朝向不准确。**
现已按显式geom变换重出 `training_demo_corrected.mp4`；原GPU轨迹和训练统计未改，
原视频保留但不再作为几何依据。修正与接触审计见 [后续记录](training_contact_audit_2026-10-25.md)。

2026-10-25。用户要求先展示GPU0训练方式。启动前物理GPU0为1 MiB/0%利用率，
GPU1有其他项目任务；本次仅选择GPU0。使用 `CUDA_VISIBLE_DEVICES=0`，程序内为 `cuda:0`。

## 训练方式与结果

显式采用 `configs/verified_support.toml`，扩大后的Position rank6先验、beta=0.5、seed0，
保留79个YCB型号、三尺度/237变体、4096世界、1 ms物理步长、84 ms策略周期。
每32个策略步收集一批交互，然后更新独立actor/critic GRU的recurrent PPO；共4次更新，
累计524288交互、4096完整回合，237个变体均有回合，成功0。

教师观察连杆接触、掌心系物体位置和手指角度，输出16手指目标与grasp score。
机械臂/两腕由独立掌心控制器接近；score控制接近/抬起指令切换。奖励包含内表面覆盖、
抬升与目标附近保持。学生阶段才通过在线DAgger学习仅用手指位置和跟踪误差的策略，
本次没有训练学生。

训练进程PID2089027正常结束，运行总墙钟约239.24 s，包含初始化、reset、图捕获、网络更新
和轨迹记录。该数字不能作为稳态训练吞吐。预算为4更新、最多0.25小时，是工程demo预算，
不是论文公开训练预算。训练checkpoint为运行目录的 `latest.pt`。

| 检查 | 结果 |
| --- | ---: |
| 逐物理步腕角越限 | 0° |
| 全批逐物理步实际腕速峰值 | 21.239943 rad/s |
| 全批逐物理步mimic最大误差 | 0.376965 rad |
| 运行错误 | 无 |
| 成功抓取 | 0/4096完整回合 |

这只是训练初期探索。已有速度和mimic问题继续记录，单次实际速度尖峰不替代论文的指令限速判据，
也不据此修改接触或惯量。没有启动长预算训练，未取得有效教师或论文性能结论。

## demo的来源与含义

在策略执行前，为四个型号各选其首个1.0尺度世界，未按成功与否筛选：

| 对象 | world | 本段训练速度扰动次数 | 本段最高升高 |
| --- | ---: | ---: | ---: |
| 糖盒 | 28 | 0 | 2.339 mm |
| 苹果 | 276 | 2 | 9.507 mm |
| 杯子 | 552 | 1 | 12.489 mm |
| 飞机B机翼部件 | 139 | 4 | 1.758 mm |

原物理模型和PPO动作保持原样，保存最初120个策略步、10.08 s逐毫秒完整qpos/qvel。
训练回合名义10 s，最后一个84 ms策略步跨过时限；任务原有reward/保持计数仍以10 s截止。
视频用记录状态重绘，按仿真时间原速播放；网络更新等待不推进物理时间，视频中省略。
视频不是重新模拟、成功抓取剪辑或预设物体轨迹。

四视图显示接近/抬起指令、手指是否接管、score和物体升高。抬起指令不等于物体已被抬起。
保留训练速度扰动，橙色提示由策略步开始前后物体速度之差检测；这些运动不能当作静置漂移。
记录器另外保存各策略步内、覆盖全4096世界所有物理子步的腕速与mimic最大值。
苹果质心约7.045 s越过桌面右边界x=0.6 m，随后落到地面；第一次训练速度扰动在7.728 s。
所以不能把它此前的位移归因于尚未发生的速度扰动。视频直接标注已越过桌边的状态。

运行目录 `runs/verified_support_ppo_demo_gpu0_20261025_184412/`：

- [修正版原速四视图视频](../runs/verified_support_ppo_demo_gpu0_20261025_184412/training_demo_corrected.mp4)
- [修正版循环动图](../runs/verified_support_ppo_demo_gpu0_20261025_184412/training_demo_corrected.gif)
- `world_{28,276,552,139}_motion.npz`：实际关节/物体状态及动作、score、扰动记录。
- `metrics.jsonl`、`status.json`、`per_variant_training_outcomes.json`：实际训练结果。
- `demo_capture.json`、`training_demo_corrected.json`：录制和修正后的渲染说明。
- `source_at_run/`：物理/训练/录制源码快照；`render_script_at_run.py`：渲染时源码。

运行资产不随Git分发，审计哈希见 `references/training_demo_2026-10-25.json`。

## 复跑

在新的空运行目录执行：

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 .venv/bin/python scripts/record_training_demo.py \
  --config configs/verified_support.toml --data-root /mnt/public/datasets/BoyaBlindGrasp \
  --prior runs/prior_coverage_20261023/position_rank6.npz \
  --worlds 4096 --iterations 4 --max-hours 0.25 --seed 0 --record-policy-steps 120 \
  --output runs/FRESH_TRAINING_DEMO
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/render_training_demo.py \
  --capture runs/FRESH_TRAINING_DEMO --video-stem training_demo_corrected
```

训练入口新增 `--config`，缺字段仍读原默认，任务/控制/优化器语义未改。
Ruff通过；学习链路专项11 passed，3.60 s；完整GPU短训练及MP4完整解码通过，预览已核查。
核心物理代码与此前159项完整CPU/CUDA回归相同，本次没有重复该完整回归。
