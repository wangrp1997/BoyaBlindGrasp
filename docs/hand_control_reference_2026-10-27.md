# 手指驱动参考与被否决的电机候选（2026-10-27）

用户要求参考其他项目的手指控制。本轮新增核对3个上游仓库9个源文件，固定提交、文件长度及
SHA-256保存在`references/hardware/hand_control_reference_2026-10-27.json`；另重新校验
DexGraspBench的4个已有源码缓存，并只读核对本机CanonDex。外部项目和共享依赖没有修改。

**结论：有直接相关的灵巧手实现可以参考，但目前实际手指速度仍未修复，正式训练继续停止。**
本轮实现并测试了原生DC电机候选；它减少了出现超速的世界，却在少量世界引入持续振荡，
因此明确否决，不写入当前训练配置。该模式只允许任务诊断，`TeacherPPO`拒绝启动。

## 核对到的实际实现

| 来源 | 固定源码中的手指控制 | 对本项目的意义 |
| --- | --- | --- |
| [MuJoCo Playground LEAP](https://github.com/google-deepmind/mujoco_playground/blob/12ad7f3842791ced39f27e5ac96d066bbe361653/mujoco_playground/_src/manipulation/leap_hand/xmls/leap_rh_mjx.xml) | Kp=3，关节阻尼0.2，armature=0.00149376，关节驱动力矩±0.2196 N·m；注释给出转子惯量和288减速比的换算 | 配套电机/减速器与力矩参数是模型的一部分；不能只看动作幅度或把这些数值当Boya标定 |
| [Playground动作更新](https://github.com/google-deepmind/mujoco_playground/blob/12ad7f3842791ced39f27e5ac96d066bbe361653/mujoco_playground/_src/manipulation/leap_hand/reorient.py) | 旧ctrl加action×0.5，位置范围限制；默认EMA系数1.0，实际不平滑；ctrl_dt=0.05、sim_dt=0.01 | 不能宣称所有成熟项目默认都做动作平滑，或都有逐物理步速度硬上限 |
| [MuJoCo Menagerie LEAP](https://github.com/google-deepmind/mujoco_menagerie/blob/f3b6013629c7b94f8ee93fd977b161fa8350f9bc/leap_hand/right_hand.xml) | 位置Kp=3、执行器Kv=0.01、关节阻尼0.03；该文件没有对应的力矩上限 | 同一只手的通用资产与训练资产参数不同，不能把两者拼成一套“官方参数” |
| [IsaacLab Allegro](https://github.com/isaac-sim/IsaacLab/blob/b8f41429d8d750c05fc9f970c595f878037aa2ea/source/isaaclab_assets/isaaclab_assets/robots/allegro.py) | ImplicitActuator，Kp=3、Kd=0.1、joint_effort_limit=0.5 N·m | 明确区分位置误差、速度反馈与驱动输出限制；PhysX实现不能直接视为MuJoCo相同动力学 |
| [IsaacLab Shadow](https://github.com/isaac-sim/IsaacLab/blob/b8f41429d8d750c05fc9f970c595f878037aa2ea/source/isaaclab_assets/isaaclab_assets/robots/shadow_hand.py) | 分关节Kp/力矩，手指阻尼0.1、腕0.5、armature=2e-4；源码说明需恢复导入丢失的部分参数 | 资产导入和求解器参数需要核实；不等于应该给Boya写入相同惯量 |
| [DexGraspBench UR10e＋Shadow](https://github.com/JYChen18/DexGraspBench/blob/d9ea6cf282de1f463c20fa54b4f68d7025bad40e/assets/hand/ur10e_shadow/right.xml) | 通用手指Kp=5、力矩±3、被动阻尼0.05、armature=2e-4，各子类有覆盖；ctrl插值后mj_step | 与我们使用的MuJoCo控制链更接近；插值本身仍不保证受外力时的实际速度 |
| 本机CanonDex，HEAD850b8be | 解析tendon-spin的Boya仿真参数，再明确区分驱动阻尼与关节黏性阻尼；核对Lab/native参数 | 可参考其参数审计方式；同样注明没有硬件力矩标定，不作为独立真机证据 |

当前模型手指原始位置增益10、执行器速度项0、被动阻尼0.05、力矩±10、armature=0。
这些与上游的差异是需要核实的来源缺口；不能仅凭别的手数值较小，就断定某个Boya数值必错。
尤其±10来自模型描述，并非本轮测得的电机输出力矩。

另核对[伯牙官网高山S1产品页](https://botyard.ai/product)：页面引用2026-09 V0.1规格，
最大关节角速度360°/s（约6.283 rad/s），支持位置/速度/力矩等控制。它与本机ROS的
3.14 rad/s软件声明不相同；产品/固件/模型版本对应关系尚未核实。因此3.14可以保留为
保守软件参考，不能直接认定为实测无载转速，也不能由网页参数反推每个关节的电机常数。

## 本轮独立候选及全对象结果

依据[MuJoCo原生DC电机说明](https://mujoco.readthedocs.io/en/latest/_static/dcmotor.pdf)，
尝试按速度反电动势减少驱动输出。`configs/finger_motor_candidate.toml`明确为未标定候选：
16主动手指改原生无状态DC电机，归一化额定电压1，无载转速假设3.14，堵转/饱和力矩
假设10 N·m，位置增益10，电压范围±0.95。实际Boya电机曲线并未由这些假设获得。

外部伺服电压为`clip(Kp×gain_multiplier×(qcmd−q)/stall_torque + vcmd/no_load_speed)`。
原先按速度积分的qcmd保持，学生仍接收q与q−qcmd；不裁实际q/qvel，不增加被动关节驱动，
不改两腕、机械惯量、接触、步长、对象或奖励。增益随机化只作用于外部位置环，
不误改DC电机的电阻常数。CPU与Warp均走原生电机实现。

运行`runs/finger_motor_237_20261027_v1/`，与前轮脚本相同的全237变体/237世界、
seed0、12.012s、逐0.5ms记录；score0、关闭外加对象速度扰动，其余原随机化与正常复位保留。
这是脚本对照，不是PPO策略成功评估。碰撞后的轨迹不相同，不把某一个世界的峰值当配对轨迹。

| 指标 | 原位置驱动、指令0.5 | DC候选、指令0.5 |
| --- | --- | --- |
| 指令最大速度rad/s | 0.599474 | 0.599474 |
| 实际最大手指速度rad/s | 52.794 | **201.865** |
| 至少一次超过3.14的世界 | 223/237 | 5/237 |
| 超3.14关节子步/总样本 | 28,468/91,099,008 | 29,885/91,099,008 |
| 逐子步腕角最大越限 | 0° | 0° |
| 正常回合复位次数 | 237 | 237 |

候选最差为master chef can、尺度1、world1、THJ2、4.139s；指令0.03977 rad/s，
驱动力矩−10 N·m、约束力矩0、被动力矩−4.697 N·m。对应84ms记录里127次速度换向，
127/168个样本超3.14，相邻子步驱动力矩反复±10。**这是持续振荡，候选不通过。**
完整速度/力矩轨迹、源文件快照和配置均保留；`peak_analysis.json`记录峰值附近样本。
原运行快照早于后补的fingerprint完整性、metadata与PPO拒绝逻辑；没有把它冒充最终源码的训练验收。

## 饱和问题的隔离证据

新增`scripts/probe_motor_saturation.py`，运行`runs/native_motor_probe_20261027_v1/`。
独立小球转子，无桌面、对象、手指接触、PPO和外部施力；初速度仅在初始状态设置，
不在运行中清零或裁剪。球质量0.01 kg、半径0.01 m，惯量4e-7 kg·m²，故意检验小惯量极端工况，
不是Boya实测电机。物理步长0.5ms，discrete积分器。

| 初速度/力矩限制 | CPU峰值rad/s | Warp峰值rad/s | 解释 |
| --- | --- | --- | --- |
| 0/±10 | 0 | 0 | 零输入静止保持 |
| 10/±10 | 12490.0 | 12490.025 | 饱和制动在此离散工况反向冲过零点，持续回摆 |
| 10/无上限 | 0.002512 | 0.002512 | 能衰减，但初始制动力矩31.847超过±10，不能采用作修复 |

安装的Warp `derivative.py`在actuator_force达到forcerange时跳过执行器速度导数，
discrete的有效矩阵分支也跳过。可读的本机MuJoCo源码`actuatorDerivSkip`有对应处理。
这与受限电机候选的异常相符；隔离CPU也出现同类现象，不能全部归因于Warp实现。
它**不证明**旧位置驱动的52.8 rad/s来自完全相同机制，更不证明所有开源手环境都有问题。
取消力矩上限、剪qvel、盲加惯量或硬化接触都不作为这轮修复。

## 代码与后续边界

新模式只作诊断。旧配置缺字段仍按position_v1，旧模型XML/fingerprint不因默认字段变化；
新模式fingerprint含外部伺服设置，检查点即便跨对象评估也拒绝混用驱动模式/参数。
`TeacherPPO`拒绝使用这个未通过的候选，正式配置仍为原位置驱动和0.5指令上限。
新增测试覆盖堵转后释放、qcmd/误差保留、CPU/Warp轨迹与部分复位、模型身份及检查点拒载。

下一步应在小规模堵转—释放工况验证带力矩限制的稳定速度反馈，并核实Boya驱动的响应与
力矩单位来源，再验收全对象；不继续用一个“最大速度”字段推导整套电机参数。
学习策略、抓取姿态规划和原论文数据分布均未因此完成或改变。

完整CPU/CUDA回归246 passed，20条已有Warp转换RuntimeWarning，360.17s；Ruff通过。
完整日志保存在`runs/hand_control_review_20261027_v1/pytest.log`，摘要和哈希写入上述审计JSON。
这些是代码检查通过，不是未标定电机候选的动力学验收通过。
