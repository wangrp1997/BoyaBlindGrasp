# 论文核对与实现约定

依据：用户提供的 `盲抓.pdf`，9 页，arXiv:2609.31323v1。
本仓库从论文独立实现；作者项目网站此前检查显示 Code Coming Soon。
硬件更换后的实验属于方法复现与适配，不能把原文成功率当作本项目结果。

## 已明确的机制

| 论文位置 | 原文规定 | 本仓库对应 |
| --- | --- | --- |
| III-A / Eq. 1 | raw finger target 与 PCA 投影混合，beta=0.5 | `PosturePrior`；需要 Boya 重定向姿态拟合，当前没有伪造 PCA 先验 |
| III-A / Eq. 2 | 教师：全手连杆二值接触、掌心系物体位置、手关节角 | CPU 参考环境提取；连杆数随 Boya 模型变化 |
| III-A | 非对称 critic 额外观察物体世界位置和速度 | actor 输入之外追加 6 维 |
| III-A / Eq. 3 | 学生只看 H=5 的 q 与 q-qcmd；旧到新；先全部 q 后全部误差 | 16 手指 × 5 × 2 = 160；腕部不进入学生 |
| III-B | grasp score 是动作，通过切换后果学习，没有稳定标签分类损失 | 实现可逆双阈值 FSM；未训练 score |
| III-C | arm 输出世界掌心 SE(3) 和 engage；不向手策略暴露内部状态 | 8 关节掌心控制与 16 手指控制分开 |
| III-C | score 低时从 lift 返回 reach，允许重抓 | `GraspFSM`；验证回退与迟滞 |
| III-D / Eq. 4 | 先通过限速形成 qcmd；积分从旧 qcmd 推进，不从实测 q 重置 | `VelocityTarget` 保留接触受阻后的持续误差 |
| III-D | 仿真 DLS IK，实机 QP；低层 PD + 重力补偿 | CPU DLS 与 MuJoCo 伺服/重力补偿已接入；实机 QP 待实现 |
| III-E / Table I | 内表面覆盖、抬高、目标附近保持；按控制周期缩放 | 当前覆盖项是物体接触连杆数量的占位近似，未完成内表面筛选与权重 |
| III-E | PPO 教师，学生在线 DAgger，对教师全动作做 MSE | 网络与全动作 MSE 已写；训练 runner 尚未实现 |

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

当前默认 gamma 阈值 0.35/0.65、engage 0.18 m、速度 1.5 rad/s、slowdown 0.15 rad、
lift 0.2 m、reward 单位权重都只是 bootstrap 设定。spawn 和掌心 world offset 是右手原始姿态下的
单物体调试配置，尚非多目标训练的抓取姿态采样方案。未挂载 PCA 时明确采用无先验配置，
不会把单位阵或随机基称为 DexYCB 先验。

## 数据用途

- [DexYCB](https://dex-ycb.github.io/)：人手抓取演示重定向到 Boya，用于拟合姿态先验；
  不能直接使用 MANO 角度或另一只机器人的 PCA。
- [GraspXL](https://huggingface.co/datasets/ethHuiZhang/GraspXL)：后续对象几何泛化评估，
  首先核对质量、尺度、坐标系、网格碰撞处理和固定评估列表。
- PPO 交互轨迹在线生成；已有 grasp motion 数据不等于该论文的 teacher 数据集。
