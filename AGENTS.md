# BoyaBlindGrasp 当前交接

更新：2026-10-22。仓库 `/home/wangrenpeng/BoyaBlindGrasp`，分支 `main`，
远端 <https://github.com/wangrp1997/BoyaBlindGrasp>。本文件替代之前累积的交接说明；
`docs/status.md` 为当前状态摘要，带日期的实验文档和 JSON 为历史证据。

## 目标与当前结论

独立复现 **See to Reach, Feel to Grasp: Learning A Blind Grasp Reflex for Anthropomorphic
Robotic Hands**（arXiv:2609.31323v1），只替换为 **UR16e＋Boya V3.2 右手**及必要适配。
目标是尽量保留原论文的桌面、对象、任务和分布。尚未取得作者原始 MJCF/训练代码及完整参数；
当前是明确标注的重建环境，`original_paper_environment=false`，不能称原环境完整复现。

已接通多对象 CPU/Warp 任务、recurrent PPO 教师、在线 DAgger 学生、重定向与 PCA 工具。
**尚无收敛策略、学习抓取成功结果或真机试验。** 糖盒脚本里腕速冲高发生在手抓住后继续下压、
把盒子挤飞的时候，角度越限仍是 0°。这不是接触求解器缺陷，不再为它改积分器或接触参数。

## 当前卡点：腕角守住，实际腕速仍不合格

- gs_s1/V3 硬件描述：FAJ3 ±15°、FAJ1 −15°～40°；速度描述 3.14 rad/s。
  来源审计 `references/hardware/boya_gs_s1.json`；`~/ros2_botyard` 保持只读。
- 当前数值限位 **版本 2**：`solref=[max(0.002,2*dt),1]`，margin=2°，
  `solimp=[0.99,0.999,0.001,0.5,2]`。**2 ms 是限位时间常数，物理步长仍为 1 ms。**
  每个物理子步累计实际越限，超过 0.5° 就拒绝该策略步；不扩大范围，不裁剪 qpos。
  旧约束版本的 checkpoint 拒绝加载。
- 默认两腕位置增益 10、执行器速度项 0、被动阻尼 0.05、力矩上限 ±10 N·m、手部 armature=0。
  指令速度上限 0.5 rad/s 不等于实际速度上限；这些仿真参数未做实机标定。
- 64-world 同一完整快照/动作：原 4 ms 两次越限约 0.561°，2 ms 为 0°；
  但 2 ms 分支实际腕速峰值仍约 10.65 rad/s，存在明显振荡。
- 参考同级 CanonDex：只加手部 armature=2e-4 后，全局峰值约 4.13 rad/s，
  原故障 world 11 约 1.02 rad/s；仅换历史腕部 PD 未改善。那是故障快照上的中途换参。
- 网络核查固定四仓库提交、校验 13 个源文件：官方 AllegroKuka 默认 armature 也为 0，
  不能将该值本身判成错误。同为 MuJoCo 的 DexGraspBench UR10e＋Shadow 使用
  手部 armature=2e-4、腕部被动阻尼=0.5。PhysX 求解器限速不能直接搬进 MuJoCo。
- **2026-10-22 已从 reset 跑完四条候选，默认模型未改，也没有裁 `qvel`。**
  12 个世界覆盖糖盒、芥末瓶、苹果、杯子各 0.8/1.0/1.2，名义复位、无随机扰动。
  自由接近、贴下限和返回的腕速都不超过 0.57 rad/s，角度越限都是 0°。
  手指闭合后当前模型峰值 10.87 rad/s，抬起指令阶段 11.26 rad/s。
  只加惯量后分别是 8.85 和 11.99；只加腕阻尼 0.5 后是 7.52 和 8.35；
  两者合用后是 5.43 和 3.36。没有一条在闭合或抬起阶段整体低于 3.14 rad/s。
  当前、腕阻尼和合用分支的最高速度样本上，接触力矩大于执行器力矩；只加惯量时，
  最高速度样本的接触力矩为 0，但该阶段仍有穿透。合用分支的手指 mimic 误差低于 0.001 rad，
  无惯量分支在接触中达到约 0.13–0.15 rad。抬起指令已发出，物体升高仍只有数厘米，
  不能当成带载搬运完成。证据 `docs/wrist_inertia_damping_2026-10-22.md`。
- **2026-10-22 接触对照已从 reset 跑完，默认模型未改。** MuJoCo 3.16 载入时 multiccd
  已开启，geom `solref` 全是 `0.008 1`。三条为当前 8 ms、接触时间常数 4 ms、以及 8 ms
  关掉 multiccd。省略了已经低于 0.57 rad/s 的贴限位停留。自由接近仍是 0.563 rad/s。
  闭合峰值分别是 11.61、11.40、12.10 rad/s；抬起指令阶段是 10.46、18.68、8.23 rad/s。
  4 ms 把最深接触距离从约 17.5 mm 收到 7.6 mm，同时把抬起峰值加大到 18.68 rad/s。
  关掉 multiccd 后穿透仍约 17.5 mm。没有一条在闭合或抬起阶段低于 3.14 rad/s，角度越限为 0°。
  证据 `docs/wrist_contact_compliance_2026-10-22.md`。
- **2026-10-22 同机参考栈已在 CPU 3.16.0 上从 reset 跑完，默认模型未改。**
  Warp 不实现 noslip，所以这组不用 Warp。参考值为 0.5 ms、接触时间常数 3 ms、
  impratio=10、noslip=5、腕阻尼 0.5、腕增益 40、腕力矩 ±1 N·m；两腕范围未锁。
  当前 CPU 闭合峰值 11.57 rad/s，与 Warp 的 11.61 rad/s 同在糖盒 1.2 的 FAJ3。
  参考栈闭合峰值 4.97 rad/s，最深距离约 −5.2 mm，抬起峰值升到 17.26 rad/s。
  自由接近时腕力矩已经饱和在 ±1 N·m。角度越限为 0°。
  证据 `docs/wrist_reference_stack_2026-10-22.md`。

**2026-10-23 糖盒 1.2 的脚本录像已经对上末端轨迹。** 掌心从 1.070 m 降到 4 秒时的 0.811 m，
抓住后仍在下降。4.76 秒抬起阶段腕速峰值 15.75 rad/s，同一时刻掌心竖直速度 −1.24 m/s，
糖盒水平速度 0.83 m/s，随后倒在桌面上。最高只抬起 13 mm。角度越限 0°。
视频 `runs/wrist_fast_sugar_20261023/sugar_1p2.mp4`。先前的接触、惯量和参考栈对照保留，
不再把这条速度当成 MuJoCo 缺陷去改求解器。

下一步停在这里。不把上述参考栈、4 ms 或关闭 multiccd 写入默认模型，
也不再扫这些参数、加硬角度限位或写入惯量。脚本能否抓起物体仍不是开始学习的前提。

优先阅读：

1. `docs/wrist_reference_stack_2026-10-22.md`：CPU 上的同机 Boya 参考栈对照。
2. `docs/wrist_contact_compliance_2026-10-22.md`：从 reset 的接触时间常数与 multiccd 对照。
3. `docs/wrist_inertia_damping_2026-10-22.md`：从 reset 的四分支惯量/阻尼对照及停止边界。
4. `docs/wrist_dynamics_2026-10-22.md`：完整状态对照、默认版本 2、逐子步力矩图与验收边界。
5. `docs/canondex_wrist_2026-10-22.md`：八组惯量/PD 分支及实际轨迹参考。
6. `docs/arm_hand_reference_2026-10-22.md`：官方源码核查、跨后端差异和后续验收建议。
7. `docs/paper_notes.md`、`docs/paper_environment.md`、`docs/assets.md`：论文及机器人依据。
8. `docs/retargeting_modes_2026-10-22.md`、`docs/reproduction.md`：先验候选与训练实现对应。

## 当前服务器环境：直接复用

解释器 `/home/wangrenpeng/BoyaBlindGrasp/.venv/bin/python`。不要复制其他项目环境，
不要先重装 Isaac/CUDA/Torch；CanonDex、Botyard 与其他项目工作区及依赖保持只读。

| 项目 | 当前实测版本 |
| --- | --- |
| Python | 3.12.14 |
| MuJoCo / MuJoCo Warp | 3.16.0 / 3.16.0 |
| NVIDIA Warp | 1.18.0 |
| NumPy | 2.5.4 |
| Torch | 2.14.1+cu130，包元数据 2.14.1 |
| dex-retargeting / Pinocchio / NLopt | 0.5.0 / 4.1.0 / 2.11.0 |
| pytest / Ruff | 9.1.1 / 0.17.1 |
| GPU / driver | 双 RTX PRO 6000 Blackwell Server Edition / 580.159.03 |
| 渲染 | EGL；录制时通过 PATH 使用 `.venv/bin/ffmpeg` |

早前使用物理 GPU 1，最新腕部诊断使用物理 GPU 0；先 `nvidia-smi` 看共享负载再选卡。
`CUDA_VISIBLE_DEVICES=0` 后程序内为 `cuda:0`。共享负载和首次编译耗时不能作为训练吞吐。
FFmpeg 为本地独立工具，`.venv/bin/ffmpeg` 链接到忽略的
`downloads/tools/ffmpeg-reader/bin/ffmpeg`；ffprobe 未安装。新克隆不自带这些本地文件。

新服务器先检查已有解释器、依赖/GPU再复用。兼容环境可执行 `python -m pip install --no-deps -e .`；
没有合适环境时才用 Python 3.12 创建 `.venv` 并安装 `requirements-lock.txt`。
学习环境快照为 `requirements-learning-lock.txt`，含重定向的快照为
`requirements-retargeting-lock.txt`；它们不是作者锁定版本，不应直接覆盖共享环境。

## 实现、资产与数据位置

- `task.py` / `warp_task.py`：论文重建任务、CAD 内表面覆盖、随机化、8 轴 DLS、指令积分、
  FSM、观测/reward/reset。`learning.py`：独立 actor/critic GRU、recurrent PPO、在线 DAgger。
  `train.py`：教师、学生、独立评估与任务诊断；工程参数在 `configs/reproduction.toml`。
- `cli rollout/record` 和旧 `env.py` 用于 ROS 资产/脚本诊断，旧占位 reward 不用于论文训练。
- 69 个机器人资产哈希通过，nq/nv/nu/neq=35/34/24/4；完整 UR 外观、Boya 约 218 mm 前臂、
  显式 flange/tool0/fabase 安装链、活动两腕和 4 mimic。不要退回缺失外观或前臂的旧模型。
- 桌面仍为用户指定 1.4×1.4 m、高 0.6 m；基座 (-0.6,0.15,0.6)、yaw pi；
  对象 spawn 中心 (0.25,0.15) m，离基座水平约 0.85 m。不是作者原始桌面资产。
- 共享数据根 `/mnt/public/datasets/BoyaBlindGrasp`，本仓库 `datasets` 为忽略的符号链接。
  YCB 80 包中 79 个可用网格；GraspXL 官方对象包及固定 seed 0 的 3028 实例已取得。
  本地对象清单不等于作者未公开的精确 split/质量/碰撞模型。
- **数据状态已更新：DexYCB 全量包现已下载，01–10 号、models、calibration、bop 目录均存在。**
  全量包 127,611,213,470 字节，下载器报告 SHA-256
  `f5b8d68cefde1cba71590ce1f2ed15ff611e0bf6001faea7e4396b5684942f8e`。
  本次独立核对大小并抽查每受试者一个 21×3 标签，10 帧均有限，其中两帧全 -1；
  缺失过滤仍必需。未在本轮重哈希整个大包或逐文件全量验收。
  详见 `references/datasets/dexycb_local_2026-10-22.json`；旧的“缺01–06”仅为历史状态。

## 重定向与先验结论

适配器调用已安装 dex-retargeting，未复制/修改上游核心。运动学、mimic、限位与梯度已验收；
本地适配层提供自由根、参考点处理和碰撞损失。当前三模式同等比较为 9,000 次求解。
仅拟合集选权重后，三模式原始验证姿态均 125/125 收敛、0/125 超过 2 mm 穿透。
Position 保留整手 PCA 主候选，Vector 保留指尖关系/开口保持的训练对比候选；不能宣称统一最优。

2026-10-23 已把 01–06 补进拟合集，09 仍只验证，10 未求解。新帧 750/750 收敛。
扩大后的试验先验在 09 号上混合限幅：Position 999 帧仍是 0/125 超过 2 mm，最大深度
0.201 mm；Vector 1000 帧是 2/125，最大 2.412 mm。旧的 249 帧 Position 先验保留。
正式先验仍未批准，默认路径未改。证据 `docs/prior_coverage_2026-10-23.md`。
同样 248 源帧的三模式 PCA 混合后，固定验证 >2 mm 为 Position/Vector/DexPilot=0/4/4。
不能直接复用 MANO 或另一只手的 PCA。

## 验证结果与重放

最近完整 CPU/CUDA 回归 **89 passed，3 条已有 Warp 转换 RuntimeWarning，40.20 s**；
最后快照/trace CUDA 专项 **2 passed，13.42 s**。pip check、Ruff、69 个资产哈希通过。
告警未修复，测试通过不等于已学会抓取。

当前默认腕部模型：64 worlds、四对象×三尺度，两组随机轨迹各 10.08 s，以及无先验 PPO
4 次更新/8192 transitions/64 个完整回合，逐物理步最大腕角越限均为 0°；成功数均为 0。
它们是运行检查，不是 Position/Vector 先验收益对照。早前大批一步检查和旧脚本视频
不能替代当前模型的长期随机接触验收。

从仓库根目录执行；新日志/输出使用空目录，保留已有证据：

```bash
.venv/bin/python -m pip check
.venv/bin/python -m ruff check .
.venv/bin/python -m boya_blind_grasp.cli inspect
CUDA_VISIBLE_DEVICES=0 BOYA_TEST_CUDA=1 .venv/bin/python -m pytest -q
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m boya_blind_grasp.train task-smoke \
  --objects 013_apple 025_mug --scales 1 --worlds 8 --seconds 5 --output runs/handoff_task_check
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/diagnose_wrist_dynamics.py \
  --snapshot runs/wrist_dynamics_2026-10-22/before_fault.npz --output runs/handoff_wrist_replay
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/compare_canondex_wrist.py \
  --snapshot runs/wrist_dynamics_2026-10-22/before_fault.npz --output runs/handoff_wrist_candidates
```

新克隆不自带数据集、故障快照、先验、轨迹或权重。固定故障重放需要同目录的
`before_fault.npz`、`action.npy`、`report.json`；详见对应诊断文档和审计哈希。
快照恢复全部已保存 Warp/task 状态和 RNG，用于固定动作重放，不含 PPO/RNN/优化器训练状态。
GPU 接触重放非逐位确定；重复误差保留，不能称精确重现最早的 1.010° 故障。

## 后续顺序与不可破坏的约定

1. 糖盒脚本的腕速尖峰来自抓住后继续下压、把物体挤飞，不是接触求解器缺陷。
   先前对照保留，不写入默认模型，不再为这条速度改积分器、接触或腕增益。
2. 01–08 拟合、09 验证、10 留出的姿态覆盖已经补完。下一步用扩大后的试验先验做等预算
   Position/Vector/无先验教师比较，不把离线穿透当成抓取成功。
3. 逐级增加对象、运行时长和 worlds；核对接触/约束容量、mimic 和 reset 成本后正式 PPO。
4. 教师有有效表现后再在线 DAgger；评估30 s，目标10 cm内连续保持2 s，报告重试/耗时。
5. 持续补作者原环境与缺失超参；实机前测量响应、速度/力/延时并补带碰撞约束的 8 轴 QP。

- 掌心控制管理 UR6＋FAJ3/FAJ1；盲抓策略只输出16手指＋score。两腕不可擅自固定、删除或混入学生。
- 学生 H=5 的实测手指 q 和 q−最终 qcmd，160 输入/17 输出，不暴露臂、物体、接触或腕部信息。
  qcmd 从旧指令按限速积分，不能用实测 q 每步覆盖；接触受阻的跟踪误差必须保留。
- 保留来源、提交和哈希；CanonDex/Botyard只读，不修改共享依赖。仿真参数不得当作实测硬件参数。
- 改任务/控制语义先核对论文；行为修改运行 Ruff、pytest 和相应 CPU/GPU 动力学检查。
- Git只保留源码、配置、审计、必要机器人网格和少量图。运行数组/视频/数据/权重/缓存/下载/环境均忽略。
  `assets/meshes/*.obj` 为必要机器人网格，不能按编译产物删除。不要推送密钥、`.env`或本机认证配置。
