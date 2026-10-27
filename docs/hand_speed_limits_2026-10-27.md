# Boya速度声明、降速与实际响应核查（2026-10-27）

用户要求降低闭合速度，并核对`/home/wangrenpeng/ros2_botyard`中的3.14rad/s上限。
该仓库全程只读。首先正常停止原正式训练，完整保存第32更新检查点及全部历史数据；
没有在运行中改变配置或裁剪实际qvel。当前没有长预算训练。

## ROS源码确认

核对的仓库HEAD为`54b34d126c9f2a66909c3fd9137f4f7f862f6a04`，逐文件哈希在
`references/hardware/boya_speed_limits_2026-10-27.json`。

| 来源 | 实际内容 | 能得出的结论 |
| --- | --- | --- |
| `dexhand_description/config/gs_s1/joint_limits.yaml` | 16主动手指＋FAJ1/FAJ3，共18轴`max_velocity=3.14`，`max_acceleration=3.14` | 用户记得的3.14rad/s是正确的软件声明；四个J1从动没有独立速度命令 |
| 同文件 | MoveIt默认速度和加速度缩放均0.1 | 该规划默认请求可低至0.314rad/s；不能认为所有直接话题控制都使用此缩放 |
| `urdf/gs_s1/right_hand_macro.xacro`、`forearm_macro.xacro` | `joint_vel=3.14`并写入URDF limit | 描述层确实包含速度上限，不只腕部 |
| `config/dexhand.ros2_control.xacro` | 将min/max配置到velocity命令接口 | 接口有上限信息；仍需核对实际控制器和硬件执行链 |
| `dexhand_hardware_interface.cpp:866` | 非有限值拒收；零值或绝对值>10时换成3.14，其余直接写`speed_rad` | 这一驱动分支本身没有对所有输入强制clamp到3.14；不能由此推断ROS全链或固件完全没有限制 |
| `dexhand_controller.hpp:121` | 直接位置控制补齐速度`default_vel_=1.5708` | 原仿真1.5指令接近此软件默认值，但不代表实际动力学或安全抓取速度已匹配 |

没有真机测速或固件硬限验证，因此不把3.14声明说成已经证明的逐子步机械硬上限。
MuJoCo模型目前没有等价的实际关节速度约束，限制qcmd增长速度无法保证qvel始终受限。

## 已执行的降速

当前训练配置`configs/guarded_reacquire_candidate.toml`的`finger_speed`由1.5降为0.5rad/s；
原速度随机倍率0.8–1.2保留，指令上限范围成为0.4–0.6rad/s。
这是用户要求的保守Boya适配值，不是作者参数或硬件实测值。
旧运行的冻结配置仍为1.5，没有改写历史数据。奖励、score、臂目标、碰撞、步长、
质量/惯量、阻尼/增益及力矩上限没有改变；本轮没有实现新的加速度限制。

## 逐物理步验证：实际速度仍未修复

新增`scripts/validate_hand_speed.py`；运行
`runs/slow_hand_speed_237_20261027_v2/`覆盖全部237变体、237世界、12.012s，
在每个0.5ms物理子步记录16个主动手指关节的实际速度、指令速度及驱动/约束/被动力矩。

这是脚本控制诊断：固定score0、开合目标，保留PCA和正常失败/时限复位；
仅在诊断中关掉外加对象速度扰动，以检查机器人响应。它不是当前策略重放、PPO或抓取成功评估。
模型随机化保留；初始一次reset显式给每个世界一个变体，237/237均覆盖。

- 指令速度最大0.599474rad/s，逐子步验证符合各世界随机化后的指令上限。
- 实际速度峰值52.794rad/s：糖盒0.8、world6、LFJ3，9.807s。
- 对应本次积分子步的指令速度0.116494rad/s，驱动力矩3.0305N·m、约束力矩0、
  被动力矩−2.6199N·m，物体线速度1.2827m/s。约束力矩包含接触/限位/耦合，不能单独当接触力矩。
- 91,099,008个关节子步样本中28,468个超过3.14（0.03125%），223/237世界至少出现一次。
- 逐子步腕角越限0°，正常回合复位237次；没有裁剪或改写实际状态。

**结论：名义闭合降速已生效，但实际速度响应仍不合格，不能据此恢复正式训练。**
本轮全对象逐子步脚本与先前三段PPO录像的采样、动作和对象范围不同，
不能把52.8与录像里的15.3直接当作降速前后性能差异；也不能用该脚本证明策略会把物体打飞。
峰值所在策略步的真实状态速度/力矩序列保存在`peak_policy_step.npz`。
单纯继续减小指令数值不能替代速度响应、驱动力矩/传动模型与接触释放过程的核对。

## 原正式训练的最终状态

`runs/warp_teacher_guarded_formal_gpu0_20261027_v1/`正常按停止请求结束：
32更新、4194304交互、34336完整回合，成功0、掉落3894、不可达1。
运行3827.51s，约15:03停止；PID1655173已退出。latest和第25更新权重均保留，网页仍显示该历史运行。
`stop_reason.json`记录此次用户要求降速与核对硬件限速的停止原因。
之前预计18:00结束的4小时预算已经中断，不再作为当前完成时间。

## 参考项目和论文的适用范围

- [目标论文III-D](https://arxiv.org/html/2609.31323v1#S3.SS4)限制指令速度并积分旧qcmd；
  没有公开可直接搬到Boya的最大速度/伺服参数，也没有保证接触中实测qvel逐子步不超过指令。
- [DexGraspBench固定提交](https://github.com/JYChen18/DexGraspBench/tree/d9ea6cf282de1f463c20fa54b4f68d7025bad40e)：
  UR10e＋Shadow使用ctrl插值后mj_step，以及配套的力矩、阻尼、armature；说明需要核对整套驱动，
  不能把Shadow数值当成Boya硬件。复核既有3个固定提交源码缓存的SHA-256；本轮GitHub网页缓存未命中、raw连接重置，未声称重新下载成功。
- [NVIDIA AllegroKuka固定配置](https://github.com/isaac-sim/IsaacGymEnvs/blob/aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3/isaacgymenvs/cfg/task/AllegroKuka.yaml)：
  手指40/5的刚度/阻尼、0.35N·m力矩上限；相应源码已重新校验本地缓存。该模型与Boya不同，不直接复制这些值。
- [mjlab执行器文档](https://mujocolab.github.io/mjlab/main/source/actuators.html)：
  区分PD、原生隐式驱动及电机转矩—转速饱和模型。其DC模型可作实现依据，仍需Boya参数来源和CPU/Warp支持验证。

本轮没有改积分器、提高接触硬度、锁手腕或凭空增加惯量，也没有把3.14用于裁剪qvel。

## 代码检查

Ruff通过。完整CPU/CUDA回归242 passed、14条已有Warp转换告警、461.20s。
这保证既有代码回归没有失败，不代表上述实际速度问题已解决。

降速配置另经原生CPU香蕉/杯子2世界5.04s运行检查，状态有限；该检查没有有效内表面接触，不能用来证明接触中限速。
