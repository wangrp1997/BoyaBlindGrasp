# 论文核对与实现约定

依据：原始 arXiv:2609.31323v1 PDF，9 页；服务器重新下载的 SHA-256 与 `paper_source.json` 相符。
本仓库从论文独立实现；作者项目网站此前检查显示 Code Coming Soon。
硬件更换后的实验属于方法复现与适配，不能把原文成功率当作本项目结果。

## 已明确的机制

| 论文位置 | 原文规定 | 本仓库对应 |
| --- | --- | --- |
| III-A / Eq. 1 | raw finger target 与 PCA 投影混合，beta=0.5 | `PosturePrior`；需要 Boya 重定向姿态拟合，当前没有伪造 PCA 先验 |
| III-A / Eq. 2 | 教师：全手连杆二值接触、掌心系物体位置、手关节角 | 新 CPU/Warp 任务提取；连杆数随 Boya 模型变化 |
| III-A | 非对称 critic 额外观察物体世界位置和速度 | actor 输入之外追加 6 维 |
| III-A / Eq. 3 | 学生只看 H=5 的 q 与 q-qcmd；旧到新；先全部 q 后全部误差 | 16 手指 × 5 × 2 = 160；腕部不进入学生 |
| III-B | grasp score 是动作，通过切换后果学习，没有稳定标签分类损失 | 可逆双阈值 FSM；PPO 与 DAgger 都保留 score 动作，尚未学得有效行为 |
| III-C | arm 输出世界掌心 SE(3) 和 engage；不向手策略暴露内部状态 | 8 关节掌心控制与 16 手指控制分开 |
| III-C | score 低时从 lift 返回 reach，允许重抓 | `GraspFSM`；验证回退与迟滞 |
| III-D / Eq. 4 | 先通过限速形成 qcmd；积分从旧 qcmd 推进，不从实测 q 重置 | `VelocityTarget` 保留接触受阻后的持续误差 |
| III-D | 仿真 DLS IK，实机 QP；低层 PD + 重力补偿 | CPU/CUDA 8 轴 DLS、Eq. 5 指令速度跟踪与重力补偿；实机 QP 待实现 |
| III-E / Table I | 内表面覆盖、抬高、目标附近保持；按控制周期缩放 | 新任务以真实 CAD/接触法向筛选掌侧表面；显式连杆权重，数值仍为未公开参数的工程设定 |
| III-E | PPO 教师，学生在线 DAgger，对教师全动作做 MSE | 循环 PPO、在线学生执行/教师标注、17 维 MSE 已运行检查；未完成正式训练 |

动作先验的核心公式：`qtarget = (1-beta)*qraw + beta*(W.T@W@(qraw-mean)+mean)`。
速度控制的实现顺序：`qcmd[k] = qcmd[k-1] + qdotcmd[k-1]*dt`，随后按目标与当前指令的差计算新速度。
部署必须记录发送到驱动前的限速位置指令，不能拿 raw action 替代 qcmd。

## 原文训练与验证参数

- 原机器人为 Flexiv Rizon 4（7 DoF）+ Robotis HX5-D20-MRT（20 DoF）。
  文中未另列像 Boya 这样的两个额外腕关节；掌心朝向由机械臂模块控制，实验包含转腕拧灯泡。
- 仿真 MuJoCo Warp，4096 worlds，dt=4 ms，21 physics steps/action，周期 84 ms，约 11.9 Hz。
- 本模型的初始步长检查发现：4 ms 下脚本闭合约 1 s 的 mimic 误差约 0.1 rad；
  2 ms 约 0.013 rad；1 ms 约 5e-5 rad。因此当前使用 1 ms × 84 steps，保持 84 ms 策略周期。
  这是 Boya 适配选择，不是原文参数，也不能据此推广到所有接触场景。
- 训练 episode 10 s；实机低层 1 kHz、arm 模块 200 Hz、hand policy 约 11.9 Hz。
- actor 和 critic 各有一层 GRU256，再接 ELU MLP(256,128,64)；学生直接 MLP(256,128,64)。
- 原学生输入 200，动作 21；Boya 适配为 160 与 17，不能复用原机器人的维度和 PCA 基。
- YCB 多尺度训练。随机化对象质量/姿态/尺度、掌心偏移、物体速度扰动、手指速度上限和伺服增益。
- 评估允许 30 s 和重试；物体在目标 10 cm 内连续保持 2 s 算成功。
  训练 10 s 与评估 30 s 是不同设置。
- YCB 78 个实例、GraspXL 3028 个随机对象用于报告；其准确资产清单和划分没有在手头 PDF 中给出。
- Ferrari–Canny epsilon 是评估指标，不是该方法的训练奖励。
- 仿真 96% / 95% 是论文结果；29 个实物的展示不能解释为经过重复试验的实机成功率。

## 尚缺数值与本项目默认值

论文未完整公开 reward 权重、连杆覆盖权重/内表面定义、PPO 超参、随机化范围、PCA rank、
score 阈值、engage 距离、预抓姿态、控制增益、速度上限及动作归一化细节。
这些参数必须标为工程设定，再通过消融验证。不能声称“其他全部和原论文一致”。

当前默认 gamma 阈值 0.35/0.65、engage 0.27 m、速度 1.5 rad/s、slowdown 0.15 rad、
lift 0.2 m、reward 单位权重都只是 bootstrap 设定。新任务使用固定掌心系物体偏移、固定 home lift，
多对象/尺度/姿态/质量等随机化；范围及预抓参数在 `configs/reproduction.toml`，仍需可达性与训练验证。
2026-10-22 已取得 DexYCB 全量包与 01–10 号目录；最新大小/标签抽查见
`references/datasets/dexycb_local_2026-10-22.json`。既有实验仍使用冻结的 07–10 子集；
已拟合试验先验，正式 Boya PCA 尚未批准。抽检仍有全 -1 缺失帧，读取入口保留过滤。
省略 PCA 必须显式选择无先验消融，不会把单位阵或随机基称为 DexYCB 先验。
实现对应及最新验证见 [reproduction.md](reproduction.md)。

## 数据用途

- [DexYCB](https://dex-ycb.github.io/)：人手抓取演示重定向到 Boya，用于拟合姿态先验；
  不能直接使用 MANO 角度或另一只机器人的 PCA。
- [GraspXL](https://huggingface.co/datasets/ethHuiZhang/GraspXL)：官方对象包已校验，固定 3028 实例用于独立泛化评价；
  列表不是作者原列表，质量/碰撞处理仍为工程设定。
- PPO 交互轨迹在线生成；已有 grasp motion 数据不等于该论文的 teacher 数据集。

2026-10-22 的固定预抓、掌心偏移、限位后 DLS 分配及接管时机见
[机器人预抓校准](pregrasp_calibration_2026-10-22.md)。这些数值是 Boya 工程适配，未完成有效包覆/抓取验证。
