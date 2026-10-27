# 冻结教师 score 干预诊断（2026-10-26）

当前冻结教师的确定性输出未跨抬升阈值；独立覆盖 score 后，实际 Warp 抬升与低分回切均正常。
这次结果支持继续学习抓持/抬升时机，不能把“无抬升切换”本身判成状态机或机械臂故障。
没有修改生产任务、score 阈值、奖励、训练权重或当前配置，也没有启用新的长预算训练。

## 实验身份与边界

- GPU 0，实际 MuJoCo Warp 动力学，0.5 ms × 168、84 ms 策略周期。
- 沿用此前独立诊断的冻结第 56 更新教师：7,340,032 transitions、57,344 回合、训练累计成功 1。
  该权重 SHA-256 为 `a9b9c4357e0557c2d7b9948a6e62609b307cde3e0950262b3a52035e5461a1a2`。
- 三个独立世界：糖盒 `004_sugar_box`、苹果 `013_apple`、杯子 `025_mug`，均尺度 1.0、名义复位。
- Position rank6 先验，beta=0.5；与冻结教师一致，不添加手指动作脚本。
- 为兼容这份权重，显式使用 `configs/verified_support_time_limit_legacy.toml`。
  当前默认的 failure_reset_v1 未回退，跨结束模式检查点保护未绕过。
- 四个分支均恢复同一完整 task/data/model/RNG 快照，GRU 从零初始化。
  只替换发送到环境的 score；16 维手指动作仍由各分支当前观测的确定性教师均值生成。
  轨迹改变后手指输出可随闭环观测改变，并非事先固定的同一手指序列。
- 各分支运行 143 个策略步，即 12.012 s。记录策略边界状态，不据此宣称逐子步峰值或 30 s 评估结果。
- 没有强制 engage。它由掌心到初始物体估计距离 <0.27 m 自然锁存，**不是接触或抓牢证明**。

## 实际结果

工程阈值保持 `gamma_low=0.35`、`gamma_high=0.65`。
score 在策略步起点读取；本步物理积分中首次 engage 后，要到下一步才读取 score 切换。
表内时刻为相应策略步结束的记录时刻，不能视为精确的子步事件时间。

| 对象 | 首次观察 engage | 原教师 score 范围 | 原教师抬升 | score=1 首次观察抬升 | 高后低返回接近 |
| --- | --- | --- | --- | --- | --- |
| 糖盒 1.0 | 2.184 s | 0.3545–0.3851 | 无 | 2.268 s | 6.048 s |
| 苹果 1.0 | 2.268 s | 0.3562–0.3872 | 无 | 2.352 s | 6.048 s |
| 杯子 1.0 | 2.268 s | 0.3454–0.4085 | 无 | 2.352 s | 6.048 s |

- 原教师及固定 score=0 分支：三个世界均无抬升切换。
- 固定 score=1 分支：engage 前没有越过门槛，engage 后三个世界均切换一次抬升。
  实际掌心最高约 1.26988 m，最小掌心到抬升目标距离分别为 0.12286、0.12007、0.12027 mm。
- 高后低分支：前 71 步 score=1，随后 score=0；三个世界都在第 72 步结束（6.048 s）观察到返回接近。
- 四分支 × 三世界 × 143 步，实际 phase 与 engage/score 回滞条件不符数为 0。
- 固定高分在刚 engage 时就抬升，早于有效抓持；本次为**空手抬起**，三个世界覆盖/物体升高均为 0，成功均为 false。
  这验证抬升指令与机械臂运动通路，不能证明学会抓取，也不能据此判定已有手指策略绝无抓持能力。
- 既有 CPU/Warp 空手高分回归：`2 passed in 11.28s`。它们单独设置 engage 验证空手不获成功，
  与本次自然 engage 的实际 YCB 轨迹诊断互补；没有改测试或生产实现。

此前 0/12 的 30 s 独立诊断没有逐步记录 score，不能把本轮三对象 12 s 的数值冒充旧 12 回合全程日志。
本轮使用确定性均值，不能从其低分推出随机探索训练中从未给出高分。训练进展仍需有效抓持、
自主抬升尝试和独立成功率的趋势来判断，不能要求当前权重先成功才继续训练。

## 复核与可视化

**清理备注：** 用户随后要求删除旧训练检查点。上述冻结权重及旧评估目录已删除，
以下命令仅为历史复核方式，当前无法直接执行；本轮score诊断轨迹/视频/汇总仍保留。
删除清单与原哈希见 `references/old_training_cleanup_2026-10-26.json`。

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/check_score_lift.py \
  --checkpoint runs/failure_reset_20261026_v1/frozen_policy_evaluation/frozen_teacher.pt \
  --config configs/verified_support_time_limit_legacy.toml \
  --prior runs/prior_coverage_20261023/position_rank6.npz \
  --output runs/score_lift_recheck
```

实际证据目录 `runs/score_lift_20261026_v1/`：
`report.json`、`initial_state.npz`、四个分支 NPZ、`diagnostic.log`、`regression.log`，
以及保存的诊断/录像源码。`score_comparison.mp4` 约 164 KiB，左原教师、右固定 score=1。
录像只展示策略边界记录，约 12 fps、无轨迹插值或物理重算；并非逐子步接触检查。
`score_comparison.png` 展示三对象四分支的 score、phase、掌心高度、物体升高。
原始数组、视频、权重和临时二进制模型均保持忽略，不提交 Git；审计哈希见
`references/score_lift_diagnostic_2026-10-26.json`。
