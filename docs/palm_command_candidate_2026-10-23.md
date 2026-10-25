# 掌心指令参考候选：CPU/Warp 接入与验收

2026-10-23。承接[源码与构型对照](palm_control_references_2026-10-23.md)。
本轮将指令积累修正接入 CPU/Warp，并补充原有限位 margin 与指令范围的适配。
物理步长、接触、惯量、腕增益、硬件范围和故障容差均未改。
当前 TOML 默认选择 command_margin，历史 measured/command 模式保留以重放旧证据。
历史配置缺少模式字段时仍按 measured 解释。

## 控制修改

`task.palm_ik_reference` 支持：

- `measured`：旧模式。由实际掌心状态求 DLS，再积分旧关节指令。
- `command`：工程候选。在独立 scratch 数据中，用旧 8 轴 qcmd 构建掌心状态，
  在同一配置内计算误差/Jacobian 并积分 qcmd，再由原 Eq.5 伺服跟踪。
- `bounded`：未采用的实验分支，保留实际反馈、按已有力矩/位置增益限制 UR6 指令误差。
  糖盒腕速反增至 30.69 rad/s、UR 误差 0.534 rad；未进入全规模学习验收。
- `command_margin`：当前默认。在 command 分支上，将两腕指令范围留出已经存在的数值 margin。
  当前 2° margin 下，FAJ3 指令约 −13°～13°、FAJ1 约 −13°～38°。
  物理范围仍分别为 ±15°、−15°～40°。从指令带外开始时按原速度上限逐步返回，
  不跳变目标、不覆盖实际 qpos/qvel。UR6 和两腕继续全部参与 DLS。

CPU 使用独立 MjData，只调用 kinematics/comPos；Warp 使用独立派生数据，只调用
kinematics/com_pos。派生数据不执行碰撞求解或积分，每次求解前由当前 task/qcmd 重建。
实际仿真 qpos/qvel、接触求解器状态不因这一计算被覆盖。

保留 8 轴 DLS、固定 reach/lift 目标、可逆 score FSM、16 手指旧 qcmd 积分和速度前馈。
学生输入/输出保持 160/17，没有给策略增加臂、腕或对象信息。
这是对论文未公开的机械臂目标生成细节所作的明确工程候选，不称其为作者原代码。
Robosuite/mjctrl 用于核查真实动力学执行链；不能把它们的伺服数字或零速度目标直接拼入论文 Eq.5。

检查点载入新增模式匹配：历史检查点无此字段时按 measured 解释，不能静默载入 command 环境。
模式已写入配置及快照 identity；派生 planner 由已保存状态重建。

## 为什么 command 分支还需要指令余量

仅 command 的自由接近回归测得掌心误差 0.375 mm，但姿态约 2.014°，
未达到原有 0.5° 标准，所以没有以放宽标准来接纳它。
FAJ1 当时指令为 −15°，实际约 −13.020°：旧数值限位在距物理边界 2° 时已产生约束反力，
弱腕部伺服不能准确跟踪这一区域内的目标，规划姿态与实际姿态因此不同。

[MuJoCo joint margin 文档](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-joint-margin)
说明限位在距离小于 margin 时就开始作用。这是已有模型参数的语义，不是已定位的引擎 bug。
command_margin 只令目标避开这一作用区，保留原物理缓冲及完整硬件范围。
同一自由接近检查的位置/姿态误差为 0.815 mm / 0.0231°，满足原有 3 mm / 0.5° 标准。
四模式实际腕角、指令与误差原始表见 `runs/palm_free_pose_comparison_20261023.json`。

## 已完成验证

- 接入后的 CPU 糖盒重放与此前独立 monkeypatch 候选 qpos/qcmd 数组逐元素相同。
  仍为最大升高 73.041 mm、保持 0 s、无任务成功；没有把 7.3 cm 当成完成搬运。
- 接入后完整 CPU/CUDA 回归：93 passed、2 条已有 Warp 转换 RuntimeWarning，31.86 s。
  其中包括受阻时已到达的指令不继续漂移、CPU/Warp 不同实际偏转状态的控制一致性、
  command 模式短时真实动力学/局部 reset，以及不同控制模式的检查点拒载。
- 新增所有模式的完整快照重放、trace 不改变动力学、带外指令恢复和自由接近精度覆盖。
  最新 command_margin 默认完整回归：115 passed、7 条已有 Warp 转换告警，98.65 s；Ruff 通过。
- command_margin 同一糖盒脚本：UR 误差峰值 0.04333 rad，腕速 5.83583 rad/s，
  物体最高升高 73.040 mm，保持 0 s，任务仍未成功；mimic 峰值 0.16968 rad、自身穿透 13.376 mm。
  不将这条脚本表现当成收敛策略或硬件响应验收。

## 全对象、4096 worlds 验收

运行 `runs/palm_command_full_ycb_4096_20261023_125007/`，启动 PID 3490160。
79 YCB 对象×3 尺度、237 变体、4096 worlds，Position rank6、beta=0.5、seed=0。
从 reset 开始，用 recurrent PPO 的真实探索动作验收，最多 4 次更新或 0.25 小时预算。
该短预算用于控制验收，不是论文公开训练预算，也不声明收敛。

入口新增：

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/train_full_ycb.py \
  --data-root /mnt/public/datasets/BoyaBlindGrasp \
  --prior runs/prior_coverage_20261023/position_rank6.npz \
  --output runs/palm_command_control_recheck \
  --worlds 4096 --iterations 4 --max-hours 0.25 \
  --palm-ik-reference command_margin --capture-failure-snapshot --trace-wrist
```

逐物理步 trace 覆盖实际腕速、mimic 误差和约束力矩；原逐子步腕角故障检查保持。
若故障，保存完整故障前 task 快照、动作、故障后状态及完整腕 trace。
快照仍不含 PPO/RNN/优化器续跑状态。训练状态以该目录 status/failure/metrics 为准。

该 command 运行已在预算内结束：4 更新、524288 transitions、4096 完整回合，
逐物理步腕角越限最大 0°、成功 0。腕速峰值 19.184 rad/s、mimic 0.38397 rad。
它通过本次运行检查，但上述自由接近姿态检查未通过，不能仅凭没有中断就设为默认。

运行时发现旧 trace 的稀疏 Jacobian 非零数累加器在 CUDA graph 内重绑 Tensor，
会使捕获的初始输入存储被释放/复用，产生不可信的大整数。
该运行的 `constraint_J_nnz_excess` 全部作废；不据此使用力矩分解结论。
腕角检查来自独立任务守卫，腕速/mimic 来自固定 trace 缓冲，此处没有覆盖物理状态。
原日志保持，启动时 diagnostics 源码副本保留在该目录。

记录器已改成保持分配的原位更新，并增加稀疏模式 CUDA graph 存储与重放测试。
另将非活动 solver 行改为显式屏蔽，避免 NaN×0 传播到只读力矩统计；
完整快照的未使用分配区按原始位比较，保留 NaN payload，同时独立检查实际 qpos/qvel 有限。
后续 command_margin 全规模验收使用修正后的记录器：
`runs/palm_command_margin_full_ycb_4096_20261023_131956/`，PID 3543836，
同一 79 对象/237 变体、4096 worlds、先验和四更新预算。
该运行已在四更新预算内完成：524288 transitions、4096 个完整回合、成功 0；
全程逐子步最大腕角越限 0°，没有触发容量或非有限状态检查。
实际腕速峰值 21.3856 rad/s、mimic 峰值 0.31317 rad，仍明显；
修正后的 Jacobian 非零数窗口超额为 0。墙钟约 585.65 s，包含 trace 和共享负载，不能当训练吞吐。
该证据支持采用掌心指令修正，不能当成已完成手部接触/硬件标定或学会抓取。

本机[糖盒对照图](../runs/palm_command_margin_comparison_20261023/comparison.png)
及同目录 PDF 显示目标、指令正运动学、实际掌心与腕速完整时序。

## 对 MuJoCo 的判断边界

现有证据支持优先修正掌心控制实现与机器人适配：只改变控制参考、保持同一 MuJoCo 模型，
糖盒原来的指令越过目标现象和跟踪误差明显改善。外部 mjctrl、DexGraspBench 也有
MuJoCo 上执行机械臂/灵巧手动力学的公开代码。

这不能证明当前接触几何、惯量、伺服或 mimic 参数都已经正确，也不能把有限刚度约束等同于
任意冲击下的刚性机械挡块。剩余异常应依据完整轨迹逐项核查；现阶段没有定位到 MuJoCo 引擎 bug。
不以换引擎、改求解器参数或剪实际状态作为本轮控制修正。
