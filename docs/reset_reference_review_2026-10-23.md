# 抓取环境的初态实现：五个开源项目核查

2026-10-23 直接阅读官方源码，核对五个仓库 HEAD 后按提交下载16个源文件。
原始字节通过 GitHub Contents API 的 base64 内容取得，保存在忽略的
`downloads/reset_references_2026-10-23/`；提交、文件 SHA-256、Git blob SHA 与来源见
`references/reset_reference_review_2026-10-23.json`。没有安装或运行这些项目，也没有改训练参数。

## 目标论文公开到哪里

[论文表 I](https://arxiv.org/html/2609.31323v1) 将 z_rest 定义为回合起点的落稳高度。
IV-A 说明随机化质量、位姿、尺度等，但没有给出初态生成算法、等待时长、速度容差、摩擦值，
也没有说明初始位姿是否离线落稳后缓存。不能从 settled 一词推断出具体 reset 算法。
[作者官网](https://blindgraspreflex.github.io/) 本次复查仍标注 Code (Coming Soon)。

## 实际源码行为

| 项目 | 核查到的初始化行为 | 可借鉴与边界 |
| --- | --- | --- |
| ManiSkill PickSingleYCB | 用碰撞网格底部求贴桌高度；固定物体 x/y 旋转，只随机平面位置和 yaw；基类 reset 清零动态物体线/角速度 | 属于直接放置，不依赖物体从高处掉下。其 YCB 加载器使用预处理的多凸块碰撞，不能把原扫描网格和资产朝向视为同一环境。该任务另有对象排除列表，不能照搬改变本项目全对象分布。 |
| RobustDexGrasp teacher | 读入每对象的最低点元数据，设置 z=0.773−最低点，随机 xy/yaw；C++ reset_state 设对象速度为零，清除广义外力 | 是最接近的臂手抓取参考，但后端为 RaiSim。所查训练初始化没有 roll/pitch 随机化；存在自碰撞检查和重置，不能把这些筛选照搬成静止失败时换对象。 |
| robosuite Lift | 按对象 bottom_offset 和桌面参考位置放置，默认只随机 z 轴旋转；重置仿真后设置自由关节位姿 | 默认 Lift 还人为留有1 cm高度偏移，并非严格零落差初始化。它可参考放置坐标和资产定义，不能据此断言所有开源任务开始时都绝对静止。 |
| RLBench | 恢复任务初态，随机布置并检查碰撞/可行性；正式回合前推进10步物理仿真，源码明确用于让对象落稳 | 将准备阶段放在回合之外；这里是固定步数，没有本项目自定的连续200步速度门槛。CoppeliaSim/PyRep 后端的步数不能直接等同于本项目等待秒数。 |
| DexGraspBench | 用给定对象姿态和零 key_qvel 重置 MuJoCo；对象保持自由关节；但全局重力关闭，桌面评估随后给对象施加向下等效重力外力 | 它是预给定抓取轨迹的评估协议，可参考重置与多凸块资产，不应把关闭重力或阶段性力协议搬进本论文 PPO。 |

上述项目都使用接触物理；“不靠调大摩擦初始化”不等于“接触中没有摩擦”。
平衡起点需要合适的支撑接触、重心和姿态，支持力与重力及其力矩要平衡。
最低顶点刚好触桌和初速度为零只定义起始状态，不能保证下一物理步仍然静止。

## 固定提交与源码入口

- ManiSkill `62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3`：
  [YCB任务](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/tasks/tabletop/pick_single_ycb.py)、
  [reset与速度清理](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/sapien_env.py)、
  [YCB碰撞资产](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/utils/building/actors/ycb.py)。
- RobustDexGrasp `b00a6cdb162d35a9e6d4feccf6526b5e6b4b8742`：
  [teacher训练中的位姿生成](https://github.com/zdchan/RobustDexGrasp/blob/b00a6cdb162d35a9e6d4feccf6526b5e6b4b8742/raisimGymTorch/raisimGymTorch/env/envs/allegro_teacher/train.py)、
  [C++ reset](https://github.com/zdchan/RobustDexGrasp/blob/b00a6cdb162d35a9e6d4feccf6526b5e6b4b8742/raisimGymTorch/raisimGymTorch/env/envs/allegro_teacher/Environment.hpp)。
- robosuite `5ce6643f3092639d08f7b0f90ed1c6a84f50552c`：
  [放置采样](https://github.com/ARISE-Initiative/robosuite/blob/5ce6643f3092639d08f7b0f90ed1c6a84f50552c/robosuite/utils/placement_samplers.py)、
  [Lift任务](https://github.com/ARISE-Initiative/robosuite/blob/5ce6643f3092639d08f7b0f90ed1c6a84f50552c/robosuite/environments/manipulation/lift.py)。
- RLBench `02720bba4c73fe02eb75df946b8791b806028a9d`：
  [回合前10步物理准备](https://github.com/stepjam/RLBench/blob/02720bba4c73fe02eb75df946b8791b806028a9d/rlbench/backend/scene.py)。
- DexGraspBench `d9ea6cf282de1f463c20fa54b4f68d7025bad40e`：
  [模型和重置](https://github.com/JYChen18/DexGraspBench/blob/d9ea6cf282de1f463c20fa54b4f68d7025bad40e/src/util/hand_util.py)、
  [桌面评估外力](https://github.com/JYChen18/DexGraspBench/blob/d9ea6cf282de1f463c20fa54b4f68d7025bad40e/src/task/eval_func/tabletop_arm.py)。

## 对本项目的判断

本轮只做源码研究；直接贴桌、初速度零以及原有严格守卫保留，未写入新的仿真参数。
前一轮3475个未通过是本项目自定的连续速度验收结果，不等于3475个物体明显滑走，
更不是目标论文的官方门槛。判据是否过严需要完整运动轨迹证据，不能为启动而直接放宽。

优先调查两项：对象碰撞资产是否给出合理的支撑形状/接触面，以及在无手接触时，
对象在时间窗口中的实际位移、转角、接触点和支持力。
ManiSkill、DexGraspBench 的多凸块资产与本项目整物体凸包有实质差异；
这使碰撞资产成为有依据的排查方向，但还不能把它定为当前残余运动的已证实根因。

若采用每对象稳定支撑姿态库、离线预落稳缓存或新位移验收，必须单独验证并记录为工程适配，
保持全部对象和质量/尺度随机化；不能称它就是作者未公开的做法。
