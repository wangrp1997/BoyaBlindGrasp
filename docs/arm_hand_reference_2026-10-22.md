# 网络臂手环境核查：平稳运动需要哪些条件

日期：2026-10-22。按用户要求检索官方资料，并取得四个源仓库固定提交中的 13 个控制/
配置文件。文件经 Git blob SHA-1 和 SHA-256 校验，原始源码缓存在忽略的 `downloads/`。
本轮只做来源与实现核查，未安装 Isaac、切换仿真后端或修改默认模型，也没有新增动力学
验收、训练或抓取性能结果。

最有用的参照是 **NVIDIA 官方稳定性/驱动说明、Allegro＋KUKA、UR10e＋Shadow 的
Isaac Sim 和 MuJoCo 实现**。它们支持继续完善本项目的动力学适配，不能直接提供 Boya
硬件参数。单独的 Shadow/LEAP 手内操作环境只能补充手部建模证据，不能代替完整臂手验证。

## 优先参考及具体发现

| 参考 | 已核对的内容 | 对本项目的用途 |
| --- | --- | --- |
| [NVIDIA Articulation Stability Guide](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.2/dev_guide/guides/articulation_stability_guide.html) | 驱动、接触和 mimic 硬约束竞争；力矩、速度、有效惯量与步长的关系 | 建立分阶段诊断，不能只验证指令限幅或末帧角度 |
| [NVIDIA AllegroKuka](https://github.com/isaac-sim/IsaacGymEnvs/blob/main/isaacgymenvs/cfg/task/AllegroKuka.yaml)，Isaac Gym/PhysX | 手 Kp=40、Kd=5、力矩上限 0.35 N·m；手/臂 armature 默认均为 0；TGS、2 substeps、8 次位置迭代 | 核查参数的配套关系，不能把 armature=0 直接判成错误 |
| [DexGarmentLab](https://github.com/wayrise/DexGarmentLab)，Isaac Sim 4.5.0 | UR10e＋Shadow；读取 USD、IK 后下发驱动目标、密集位置路径；机器人禁用重力 | 参考完整装配、末端参考点与接近路径；仅 Python 源码不足以确认 USD 内全部物理参数 |
| [DexGraspBench](https://github.com/JYChen18/DexGraspBench)，MuJoCo | UR10e＋Shadow 的手部 armature=2e-4；腕部被动阻尼 0.5；`implicitfast`，真实 ctrl/mj_step 执行 | 同后端的动力学参照，优先设计受控惯量/阻尼对照 |
| [IsaacLab 官方 Shadow Hand](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_assets/isaaclab_assets/robots/shadow_hand.py) | 显式保留 armature、阻尼、力矩和 tendon 参数；同时有不同后端配置 | 核查导入是否丢失参数；其 tendon 关系不能替换 Boya 的 J1=J2 mimic |

### 不能把 armature=0 直接当成根因

上一轮 [CanonDex 同状态对照](canondex_wrist_2026-10-22.md) 已确认：给本模型加手部
惯量可降低所测片段的振荡，但仍有其他世界超过速度描述值。这证明它是一个有影响的因素，
没有证明它是全部问题的根因。

此次官方 AllegroKuka 源码提供了直接反例：配置默认 `allegroArmature=0`，并在
`populate_dof_properties` 中实际写入该值；同时使用较强驱动阻尼和较低手指力矩上限。
因此应共同核对质量/惯量、驱动和求解方式。该配置的注释还明确讨论了较重旧 URDF
运动更平顺、较轻新 URDF 动作偏快的问题；运动外观本身不等于硬件动力学已匹配。

该官方配置虽然提供动作平滑项，但默认 `actionsMovingAverage=1.0`，不产生时域平滑。
机械臂目标按动作增量积分，手指目标映射到关节范围后限幅。不能将其稳定性统一归因于
“用了轨迹规划/动作滤波”。这些都需逐项目看实际启用的路径。

### DexGarmentLab 的可用范围

已核对 `DexRight_Ur10e.py` 和 `BimanualDex_Ur10e.py`：实际用 IK 得到关节目标，
再 `apply_action` 和 `world.step`；密集路径方法把笛卡尔直线采样后逐点求 IK。
其 RMPFlow 路径在所查版本标为 deprecated，初始化也被注释，不能把它说成默认控制器。
初始化中含默认姿态，机器人明确禁用重力。驱动和碰撞设置还依赖另行下载的 USD，
本轮未下载该模型包或运行仿真，故没有核验其实际惯量、力矩和关节速度读回。

### 同为 MuJoCo 的参照更直接

DexGraspBench 的 `assets/hand/ur10e_shadow/right.xml` 明确给出：

| 参数 | UR10e＋Shadow 参考 | 本项目当前 Boya |
| --- | --- | --- |
| 手部附加惯量 | 2e-4 kg·m² | 0 |
| 腕部被动阻尼 | 0.5 N·m·s/rad | 0.05 N·m·s/rad |
| 腕部位置增益 | 两轴分别 10 / 8 | 两轴均 10 |
| 腕部执行器速度反馈 | affine bias 第三项默认为 0 | 0 |
| 腕部力矩上限 | 分别 ±10 / ±5 N·m | 均 ±10 N·m |
| 手指默认力矩上限 | ±3 N·m，具体类可覆盖 | ±10 N·m |

参考中的腕部同样是位置弹簧加独立被动阻尼，不是所有稳定模型都必须有非零执行器 Kd。
其 UR 臂另外采用独立增益、阻尼、armature 和轴向力矩上限。本项目需要核查这些量
在整条装配链中的配套效果，不能只把一个手部数值换上就认定适配完成。

参考任务使用 4 ms，控制帮助函数插值 ctrl 后调用 `mj_step`；UR10e＋Shadow 配置
`mocap=False`。它不是单纯逐帧写 qpos 的动画，但也不是本论文的随机策略闭环训练。
借鉴其物理建模和验证方式，不替换当前论文的奖励、策略接口或任务协议。

## 为什么跨模拟器不能直接复制参数

1. **驱动离散方式有差异。** PhysX 的关节驱动在求解器内隐式处理；本项目所用
   MuJoCo `implicitfast` 是速度隐式方法，不能由名称推断两者离散响应相同。
   官方当前关节调参教程还给出同一 UR10 参数跨 PhysX 与 Newton/MuJoCo 后失稳的实例。
   这是跨后端警示，不是已经在本项目重现该实例。
2. **指令限速和求解器约束不是一回事。** Isaac 的 joint velocity limit 可由底层求解器
   实施制动；我们当前 0.5 rad/s 限制的是 qcmd 增长速度。接触/限位反力仍可造成更大的
   实际速度。IsaacLab 不同版本的配置字段语义也有变更，必须看实际写入值。
3. **惯量、阻尼、力矩和约束需要匹配。** 官方稳定性指南专门讨论了轻惯量关节、较强驱动、
   接触和 mimic 之间的竞争。仅减小步长或加强限位不能代替整套响应检查。

依据：[Isaac Sim 关节调参](https://docs.isaacsim.omniverse.nvidia.com/latest/robot_setup_tutorials/joint_tuning.html)、
[IsaacLab 驱动与关节参数](https://docs.nvidia.com/isaaclab/concepts/actuators)、
[MuJoCo 积分方法](https://mujoco.readthedocs.io/en/stable/computation/index.html#numerical-integration)。

## 用这些参考推进本项目

后续先做少量有依据的完整轨迹对照，保留原论文算法和机器人接口：

1. 从 reset 开始记录实际 q/qdot、最终 qcmd、跟踪误差、驱动/被动/限位/接触力矩，
   分别覆盖自由空间接近、靠近腕限位、手指接触和有载返回。每个物理步检查全部世界。
2. 以当前模型为控制组，分离比较手部附加惯量、腕部被动阻尼，以及两者的组合。
   `2e-4` 和 `0.5` 只作为有源码依据的仿真候选，实际值需结合 Boya 的电机/传动资料，
   或后续系统辨识；附加惯量改变的是动力学，不能无依据不断增大它来压住振荡。
3. 在相同模型、初态和控制序列下核对 CPU/Warp 短步响应，再延长轨迹并增加对象覆盖；
   同时监测穿透、mimic 误差、求解容量和跟踪性能，保留失败前完整快照。
4. 通过控制/物理验收后恢复等预算先验训练比较。脚本闭合是否抓起物体不作为学习训练
   的先决条件，响应平稳也不计为学习抓取成功。

本轮没有依据支持重装 Isaac、迁移训练主线、固定两腕或扩大硬件限位。所有默认模型
参数保持上一轮状态。源码提交、文件哈希和逐项事实见
[网络参考审计](../references/hardware/arm_hand_reference_2026-10-22.json)。
