# 掌心控制、关节构型与开源实现对照

2026-10-23。用户要求查清“为什么参考项目能执行控制，本项目却未抬升”，并尽量遵循原论文。
最初的 CPU 诊断增加入口 `scripts/diagnose_palm_configuration.py`；当时没有修改默认任务、物理参数、
学习器或已保存训练证据。下文两条原始控制假设为当时的独立诊断结果。

**本页为最初的源码/CPU 诊断记录。后续已将 command_margin 掌心修正接入 CPU/Warp 并设为默认；**
实现、仅 command 的姿态回归、命令余量依据与完整 4096-world 验收见
[掌心指令修正](palm_command_candidate_2026-10-23.md)。本页原始分支数值保留，不当作最终默认结果。

## 当前逻辑与两类未抬升

机械臂使用初始对象位置估计生成固定 reach 目标，进入距离阈值后锁存 engage。
训练教师输出 16 个手指目标和 score；教师额外看到接触、物体在掌心中的位置和实测手指角度。
score 经可逆 FSM 选择 reach/lift，lift 目标在固定 HOME 上方。学生仍仅输入手指角度及
实测角度减最终 qcmd 的历史，不输入臂、腕、接触或对象信息。

杯子训练故障时 score=0.643794，低于工程阈值 0.65，尚未切到 lift。
该策略只完成一次 PPO 更新，不能把此时 score 当成已学会的稳定性判断。
糖盒视频则是未训练定时脚本，4.032 s 后强制 score=1；抬升命令已经发出，实际运动仍有下压。
因此“尚未触发抬升”和“已经触发但没有正确跟踪”必须分别核查。

## 源码对照及可借鉴的边界

| 开源项目/一手来源 | 本轮核查的具体机制 | 对本项目的用途与边界 |
| --- | --- | --- |
| [Robosuite IK](https://github.com/ARISE-Initiative/robosuite/blob/master/robosuite/controllers/parts/arm/ik.py)、[关节伺服](https://github.com/ARISE-Initiative/robosuite/blob/master/robosuite/controllers/parts/generic/joint_pos.py) | 单末端分支基于实测 q/J 做 DLS、零空间姿态偏好；q_des 从实测 q 加有限时域增量生成，再交给伺服 | 对照机械臂目标生成和受阻误差积累。其 PD 默认速度目标为 0，还可能乘质量矩阵；不能只移植 q_des 一行、照抄增益并称与论文 Eq.5 等价 |
| [mjctrl](https://github.com/kevinzakka/mjctrl/blob/f1c82c257248e2e52b0e6c1beaf23c6a2026e4f2/diffik.py) | UR5e 的实测状态微分 IK、目标积分、ctrl 写入及 mj_step | 可运行动力学的最小机械臂参考；其积分时域和速度开关是该示例设置，不是本项目硬件参数 |
| [Isaac Lab differential IK](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab/isaaclab/controllers/differential_ik.py) | 当前 q 加 IK 增量；支持 DLS/SVD，明确要求调用方保证末端与 Jacobian 的坐标系一致 | 核对 frame、轴顺序和奇异性处理；PhysX 的执行器/限速设置不能作为 MuJoCo 实测速率约束 |
| [MuJoCo Playground Panda](https://github.com/google-deepmind/mujoco_playground/blob/main/mujoco_playground/_src/manipulation/franka_emika_panda/pick_cartesian.py)、[LEAP](https://github.com/google-deepmind/mujoco_playground/blob/main/mujoco_playground/_src/manipulation/leap_hand/reorient.py) | Panda 限定目标区域、处理无 IK 解，再真实推进动力学；LEAP 从旧 ctrl 积分，并保留 q−motor_target 历史、逐环境终止 | 参考 GPU 批量运行与诊断。LEAP 旧指令语义支持保留接触误差；它的观测还含对象，Panda 另有辅助探索复位和不同奖励，都不能整套移入盲抓复现 |
| [DexGraspBench](https://github.com/JYChen18/DexGraspBench/tree/d9ea6cf282de1f463c20fa54b4f68d7025bad40e) | 同为 MuJoCo，含 UR10e＋Shadow；区分 reset 直接设置 qpos 与运行时插值 ctrl/mj_step | 对照安装链、关节/执行器映射和带接触执行；不是本论文的盲抓 RL 控制器。之前参考参数栈已经测过，不能凭“别人能抓”继续复制接触参数 |
| [IsaacGymEnvs AllegroKuka](https://github.com/isaac-sim/IsaacGymEnvs/tree/aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3/isaacgymenvs/tasks/allegro_kuka) | 臂手批量任务、逐世界 reset 和回合统计，官方默认 armature=0 | 参考批量任务工程与失败记录；动作、观测、奖励、PhysX 参数均不是本论文原设置 |
| [DexGarmentLab](https://github.com/wayrise/DexGarmentLab/tree/e4e298e696bae5d866ded3b31e0ae27becea5376) | UR10e＋Shadow 显式命名关节，设置初始构型，以末端 frame 接 IK/RMPflow | 对照 UR＋灵巧手安装/构型；服装任务、重力及 Isaac Sim 控制栈不同，不照搬初始角度或 RMPflow 替换训练 DLS |
| [MuJoCo Menagerie UR10e](https://github.com/google-deepmind/mujoco_menagerie/blob/main/universal_robots_ur10e/ur10e.xml) | 显式关节轴、末端 site、执行器范围和力矩范围 | 核查 UR 资产约定；UR10e 尺寸、惯量和伺服不是 UR16e 标定值 |
| [Mink UR5e](https://github.com/kevinzakka/mink/blob/ae6759602593113ed7e5431ac7c65726ea27dc29/examples/arm_ur5e.py) | 在独立 Configuration 内求解并积分 IK，带姿态任务和位置/速度/碰撞约束 | 适合独立运动学核查；这个示例没有 mj_step，不能把动画中的可达性当成动力学抓取验收 |

[原论文 III-C/D](https://arxiv.org/html/2609.31323v1#S3) 明确训练用 DLS、真机用带约束 QP。
Eq.4 从旧 qcmd 积分的说明针对手指，接触跟踪误差是有意保留的信号；不应把手指改成每步实测复位。
机械臂的完整目标积分实现和数值参数没有公开，不能声称某个外部控制器就是作者代码。
[原项目页](https://blindgraspreflex.github.io/)仍标 Code Coming Soon，但已展示 Flexiv/Panda/UR5e/Kinova 换臂。
这说明六轴 UR 与模块化方法并非原则上不兼容。
[同作者 ReactiveGrasp](https://reactivegrasp.github.io/)也仍标代码待公开；其 QP 规划方法不是本论文训练 DLS 的开源替代品。

已下载且能按提交/哈希核对的源文件，与只经浏览器阅读的当前分支源文件分开记录于
`references/palm_control_references_2026-10-23.json`；网络下载失败的文件没有声称完成哈希验收。

## 构型与目标可达性

基线 CPU 从 reset 重放同一糖盒 1.2 脚本，保留物理轨迹逐毫秒 qpos 与 qcmd。
新增 scratch 观察没有改动实际积分状态；与上一版观察器 qpos、qcmd 数组均逐元素相等。

- 轨迹中原始单位 Jacobian 的最小奇异值：UR6 最小 0.09346，8 轴最小 0.27307；
  最大条件数分别 20.90、7.87。该度量混合米/弧度，依赖尺度约定；本条轨迹未出现明显秩退化，
  不能外推所有对象/构型都没有奇异性。
- 同一 DLS 在 scratch 状态假设完美伺服，可到达 reach/lift：误差约 1 mm，姿态误差小于 0.15°。
  此项没有做全路径碰撞验收，也不是带载执行。
- 即使没有接触，原分配到达糖盒 reach 时 FAJ1 仍到 −15°，FAJ3 约 −12.36°。
  构型分担会消耗两腕余量；不能由可达性推断两腕配置合适。
- 4096-world 杯子故障前，UR6/8 轴条件数约 11.30/7.03；FAJ1 已约 −15.183°，
  尚低于 0.5° 故障容差。该案例没有显示机械臂整体奇异而无解。

## 已确认的指令积累及接触

糖盒 4.032 s 切换前，原定 reach 掌心 z=0.76653 m，实际 z=0.81039 m，
但将当前 qcmd 做正运动学得到 z=0.61429 m，距目标约 196 mm、姿态偏约 29.64°。
实测姿态被接触挡住时，原控制继续在旧关节指令上积分，指令对应姿态已经越过原定目标。
之后 lift 虽已使增量指令转向上，PD 仍在追赶此前累积的较低关节目标。
这解释了为什么“向上增量”和“实际继续向下”能同时出现；尚不表示所有冲击都只由这一机制导致。

杯子故障前的完整快照有 19 条有效接触，均涉及桌面：18 条手指/桌面、1 条对象/桌面，
没有手/对象有效接触。无名指最深约 14.066 mm，小指约 13.721 mm。
这些是故障前状态的接触列表，不是对最高越限毫秒每条接触力矩的分解。

同一机器人几何做 scratch 距离复核：实际姿态手/桌最小距离约 −14.066 mm；
若准确到达杯子原定 reach 目标，保留当时手指姿态时距离约 +20.989 mm，张开手约 +41.846 mm。
因此本例不能直接归咎于固定目标必然穿桌；执行跟踪与受阻偏转需要优先核查。

## 两条从 reset 的独立控制假设

两条均保留 UR6＋两腕、16 手指及其旧 qcmd 积分、原 score/FSM、原目标、物理/接触/增益/限位。
使用同一未训练定时脚本；不是学习成功率或训练超参消融。

| 指标 | 默认实测状态 DLS＋旧指令积分 | 按关节行程归一化 DLS | 指令状态内一致 DLS/积分 |
| --- | --- | --- | --- |
| 最大 UR 指令/实测误差 rad | 0.51505 | 0.22198 | 0.04619 |
| 实际腕速峰值 rad/s | 15.75174 | 15.86936 | 6.16185 |
| 逐子步腕角越限 ° | 0 | 0 | 0 |
| mimic 最大误差 rad | 0.33920 | 0.14802 | 0.11966 |
| 最大物体升高 mm | 12.941 | 7.115 | 73.041 |
| 桌面最大穿透 mm | 2.338 | 7.588 | 0 |
| 手自身最大穿透 mm | 14.937 | 17.898 | 15.965 |
| 连续保持/任务成功 | 0 s / 否 | 0 s / 否 | 0 s / 否 |

按行程归一化只改变 DLS 中的关节度量；理想 reach 的 FAJ1 从 −15° 变成约 −1.29°，
但 15 s 后位置残差约 1.44 mm，未通过该诊断 1 mm 收敛阈值，实际接触也没有改善。
因此不能仅靠“腕部少运动”宣布修正。

指令状态分支在独立 scratch MjData 中，将掌心控制的 8 轴设为旧 qcmd，
在这一配置内计算掌心误差和 Jacobian，再积分同一指令；实际仿真 qpos 从未被覆盖。
它检验 IK 计算状态与积分状态的一致性，是明确标记的工程候选，不声称作者原实现如此。
到 4.032 s，其指令正运动学距 reach 约 0.997 mm、姿态误差约 0.014°；
后续实际掌心跟随抬升，物体一度升高约 7.3 cm，但仍掉落，没有完成目标保持。
腕速仍高于 3.14 rad/s、mimic 和自身穿透仍大；没有写入默认模型或重启正式训练。

本机[掌心高度、UR 误差与实际腕速对照图](../runs/palm_control_comparison_20261023/comparison.png)
及同目录 PDF 保留完整时序；图中两条均为脚本、均未完成保持。
四个时点的线性 Jacobian 另做中心差分核对，最大绝对误差约 2.7e-10；
该项核对命名关节列与运动学方向，不能替代动态响应标定。

## 后续具体工作与论文边界

1. 沿上述可复现的命令积累问题，核对机械臂 IK 参考、关节目标及 Eq.5 速度参考的完整一致性。
   Robosuite/Isaac Lab 的“实测 q 加增量”是有用对照，但与本项目速度前馈不是一行等价替换。
   指令状态候选也必须显式说明与论文未公开实现的关系。
2. 分开验收自由空间、受阻接近、切到 lift 后的指令/实际掌心轨迹，记录饱和、接触、mimic 和逐子步腕角。
   修正不能靠降低 score 阈值、给学生增加特权信息、固定腕部、剪 qpos/qvel 或改奖励来取得表面成功。
3. 有效控制候选需要 CPU/Warp 一致性与完整 4096 worlds 的新接触验收；单条糖盒改善不能替代杯子故障复核。
   不要求这条固定闭合脚本最终学会抓取，但不能忽略新腕角故障。
4. 继续保持全对象、论文并行规模的教师 PPO，再在线 DAgger；阶段转换 score 由原任务奖励学习。
   当前没有可宣布收敛或可部署的策略。

重放示例（使用新空目录，保留旧证据）：

```bash
.venv/bin/python -m scripts.diagnose_palm_configuration \
  --mode command_kinematics_dls --output runs/palm_configuration_recheck \
  --failure-snapshot runs/full_ycb_fault_recheck_4096_20261023_113408/before_failure.npz
```

本轮新增代码通过 Ruff；三条 CPU 动力学脚本及几何观察已实际完成。
没有修改默认训练核心，因此本轮没有把此前 89 passed 冒充为新候选的 GPU/训练验收。
