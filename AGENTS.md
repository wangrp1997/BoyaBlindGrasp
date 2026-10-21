# BoyaBlindGrasp 接手说明

更新：2026-10-21。面向实验室服务器上的接手 Agent；先阅读本文件，再部署或继续开发。
仓库：<https://github.com/wangrp1997/BoyaBlindGrasp>，默认开发分支 `main`。

## 项目背景与目标

基于论文 **See to Reach, Feel to Grasp: Learning A Blind Grasp Reflex for Anthropomorphic
Robotic Hands**（arXiv:2609.31323v1）的独立方法复现，目标机器人是 **UR16e + Boya V3.2 右手**。
视觉用于机械臂接近目标；盲抓学生策略依靠手指本体反馈与指令跟踪误差决定手指动作和 grasp score。
教师使用仿真特权信息经 PPO 学习，再用在线 DAgger 蒸馏给学生。

用户最终要求：尽量保留原论文的非机器人环境，包括桌面、对象、任务和分布，只替换机器人及必要适配。
截至本次核查，作者网站仍显示 Code (Coming Soon)，没有取得原始训练代码或 MJCF。
**当前阶段是仿真、资产与控制基础，未完成训练，也没有抓取成功结果。**

继续开发前阅读：

1. `docs/paper_notes.md`：论文公式、维度、已知参数和缺失项。
2. `docs/paper_environment.md`：原环境证据、公开回放与不可推断的物理参数。
3. `docs/assets.md`：UR/Boya 资产、装配链、驱动、待标定项。
4. `docs/status.md` 与 `docs/validation.md`：实现清单、测试结果及其适用范围。

## 服务器首先检查现有环境，能复用就复用

本次只在开发机验证，尚未登录实验室服务器。不要把本机测试描述成服务器验收。
不要先重装仿真器、创建重复 Conda 环境或迁移整个 `.venv`。
先检查服务器的 Conda/micromamba/venv、GPU 和 Python 包；选择兼容环境后再安装本项目。
不要覆盖其他项目、CanonDex 或 ROS 工作区正在使用的依赖；有冲突再新建隔离环境。

开发机已验证版本：

| 项目 | 版本 / 状态 |
| --- | --- |
| Python | 3.12.14；项目要求 >=3.12，优先复用 3.12 |
| MuJoCo | 3.16.0 |
| MuJoCo Warp（包 `mujoco-warp`，导入 `mujoco_warp`） | 3.16.0 |
| NVIDIA Warp（包 `warp-lang`，导入 `warp`） | 1.18.0 |
| NumPy | 2.5.4 |
| pytest / Ruff | 9.1.1 / 0.17.1 |
| 资产重新导入依赖 | pycollada 0.9.3；msgpack 1.2.3；zstandard 0.25.0 |
| GPU / driver | 本机 RTX 5080 / 580.95.05；服务器无需使用同型号，但必须实测 Warp CUDA |
| PyTorch | 项目 `.venv` 未安装；仅网络架构检查曾借用已有 Torch 2.11.0+cu130 环境 |
| 渲染 / 视频 | 无窗口 EGL；录制额外依赖系统 `ffmpeg` / `ffprobe` |

这里使用 **MuJoCo + MuJoCo Warp**，不是 Isaac/Isaac Lab、Isaac Gym 或仅 CPU 的 MuJoCo 训练栈。
原论文也使用 MuJoCo Warp，但论文没有给出本仓库这套精确软件版本，不能称为原作者锁定环境。
Torch 为可选依赖，当前没有训练 runner；不要为了普通物理检查先安装大型 Torch/CUDA 软件包。
`nvcc` 版本或 `nvidia-smi` 的 CUDA 字样不能替代实际 Warp 运行验证，也不要求盲目复制本机驱动。

先按服务器实际情况执行以下只读检查；不存在的工具可以跳过：

```bash
nvidia-smi
command -v python python3.12 conda micromamba ffmpeg ffprobe
# 若安装了 Conda / micromamba，查看已有环境：
conda env list
# 对每个候选环境使用其 Python 绝对路径，不要只检查系统 Python：
/path/to/candidate/bin/python - <<'PY_CHECK'
import importlib.metadata as metadata
import sys
print(sys.executable, sys.version)
for name in ('mujoco', 'mujoco-warp', 'warp-lang', 'numpy', 'torch', 'pytest', 'ruff'):
    try:
        print(name, metadata.version(name))
    except metadata.PackageNotFoundError:
        print(name, 'not installed')
PY_CHECK
```

- 核心版本一致或满足依赖且通过下文验收：复用该环境；用其 Python 执行
  `python -m pip install --no-deps -e .`，注册当前检出的项目路径。
- 只有 Isaac 或旧版本 MuJoCo，并不等于满足本项目要求。若版本不同，记录差异并验证；
  不能在未检查兼容性的情况下称为同一环境。发生冲突时保留原环境，另建项目环境。
- 没有可复用环境时，在仓库根目录创建 `.venv`，不要复制开发机 `.venv`：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
```

锁文件中的 `-e .` 相对于仓库根目录，已移除开发机绝对路径。
以后需要网络模块时，才在选定环境安装 `python -m pip install -e '.[learning]'`，
并先核对服务器已有 Torch 与驱动兼容性。完整运行不依赖本机 CanonDex/Botyard 绝对路径，
`assets/` 已包含运行所需的快照；无需在服务器重装 ROS 才能启动仿真。

## 克隆后的最小验收

从仓库根目录执行；下列 `python` 指选定环境的解释器，不一定是系统 Python：

```bash
python -m pip check
python -m boya_blind_grasp.cli inspect
python -m ruff check .
python -m pytest -q
python -m boya_blind_grasp.cli rollout --seconds 5 --output runs/server_cpu_smoke.json
python -m boya_blind_grasp.cli render --view overview --output runs/server_scene.png
python -m boya_blind_grasp.cli warp-smoke --worlds 8 --steps 100
# ffmpeg 可用时再录视频：
python -m boya_blind_grasp.cli record --seconds 10 --fps 30 --output runs/server_motion.mp4
```

先通过 CPU 与小批 GPU 检查，再逐级增加 world 数量。首次 Warp 内核编译明显更慢，不能当稳定吞吐。
`warp-smoke` 目前只是并行物理步进；没有 GPU 端掌心控制、reset、观测、reward 或 PPO/DAgger。
没有 NVIDIA GPU 时仍能做 CPU 检查，不能据此报告 GPU 验收通过。
EGL 失败时排查服务器显卡驱动/渲染库，物理步进和渲染分别记录；不要为了渲染直接重装训练依赖。
接手后将解释器路径、包版本、GPU/driver、通过项和失败原因写入新的服务器验证记录。

## 已完成与最新进度

- 独立 Python 包；完整 UR16e 外观和 V3.2 右手资产，69 个文件 SHA-256 检查。
- 完整 Boya 约 218 mm 前臂；显式 `wrist_3_link → flange → tool0 → fabase` 安装链，
  与 CanonDex 组合变换核对；官方 UR visual 与碰撞几何分组，正常预览不显示碰撞凸包。
- 完整动力学：nq=35、nv=34、nu=24、neq=4；活动两腕、16 个独立手指和 4 个从动约束。
- 掌心 SE(3) DLS 控制、限速指令积分、5 帧观测、可逆 grasp score 状态机、CPU reach/lift 参考流程。
- 教师/学生网络与全动作蒸馏损失已写；GPU 多 world 物理检查已接入。
- 最新桌面按用户要求为 **1.4 × 1.4 m，顶面 z=0.6 m**；
  box 中心 (-0.1,0.15,0.3) m，基座 (-0.6,0.15,0.6) m、yaw pi。
  基座处于宽度中线 y=0.15 m，基座中心到两侧桌边各 0.7 m。
- 这张桌面仍是 **ROS 资产调试场景**，`scene_role=ros_debug_only`，
  `original_paper_environment=false`；不是已经取得的论文原始桌面。
- 当前图示在 `docs/initial_scene.png`、`docs/forearm_detail.png`、`docs/hand_detail.png`、
  `docs/table_top_view.png`。不要退回缺基座/前臂或用碰撞凸包显示的旧模型。

## 已验证结果与实验边界

- Ruff 通过；不装 Torch 的项目环境为 **13 passed，1 skipped**；跳过的是可选网络模块。
- 腕部雅可比/有限差分、8 轴 DLS、指令积分、观测/状态机、装配变换、质量与资产校验已检查。
- 最新桌面 10.08 s CPU 脚本运动：状态有限、数值警告 0、机器人碰桌穿透和自碰撞穿透均为 0。
  该轨迹未抓起物体；视频是靠近/闭合、空手抬升、返回、张开的动力学诊断。
- Warp 8 worlds × 100 steps 已在本模型早前场景验证，状态有限，短轨迹 CPU 差异为数个 1e-6；
  **最新 1.4 m 桌面已验证完整 CPU 轨迹，服务器仍须重跑当前场景的 Warp 检查。**
- Boya mimic 步长对比：4 ms 误差约 0.1 rad，2 ms 约 0.013 rad，1 ms 约 5e-5 rad
  （特定约 1 s 脚本轨迹）。当前用 **1 ms × 84 步 = 84 ms 策略周期**；
  论文为 4 ms × 21 步。这是明确的机器人适配差异。
- 没有 PPO/DAgger runner、训练 checkpoint、多对象训练集、学习抓取成功率或真机试验。
  不要把论文的 96% / 95%、脚本闭合或空手抬升写成本项目实验结果。

## 当前卡点与建议开发顺序

1. **原论文环境未公开**：已保留官方回放的 URL、哈希和解析结果，详见
   `references/paper/environment_audit.json`。回放显示网格不是物理桌面参数。
   原 MJCF、接触/摩擦、完整对象清单/split、随机化和部分超参仍缺；继续查官方发布。
   现阶段可在明确标注的替代环境开发，不能称为原环境复现完成。
2. **有效抓取任务尚未打通**：校准预抓姿态、spawn、掌心控制参考点/偏移；
   依据真实 CAD 表面与法向实现 inner-hand coverage。
   当前 reward 的接触连杆计数只是占位项，不能原样当论文奖励训练。
3. **GPU 上仅物理**：把 8 轴 palm DLS、指令积分、FSM、观测、reward、reset 搬到设备端；
   核对 CPU/Warp 接触和 mimic，调好接触/约束容量后再逐步扩到数千 world。
4. **数据与先验**：建立 YCB 对象、质量/尺度、碰撞模型、训练/评估列表与域随机化；
   DexYCB 要重定向到 Boya 后才能拟合 PCA，不能直接复用 MANO 或另一只手的关节/PCA。
   GraspXL 用于泛化评估；这些数据尚未下载/整理进本项目。
5. **训练链路**：实现 recurrent PPO 教师（独立 actor/critic GRU、mask、非对称 critic、score），
   再实现学生 rollout 状态上的在线 DAgger，包括教师 RNN 状态和 episode reset。
   随机样本 MSE 或纯离线模仿不等于在线 DAgger。
6. **评估与实机**：区分训练 10 s 和评估 30 s；目标 10 cm 内连续保持 2 s，报告重试/耗时。
   测量真机手部响应、速度/力限制和反馈延时；补实机带碰撞约束的 8 轴 QP 与接口标定，
   然后才评估 sim-to-real 和更换机械臂控制器无需重训。当前没有证明这些结论。

## 开发约定与不可破坏的接口

- 掌心控制管理 UR6 + `FAJ3/FAJ1`，共 8 轴；盲抓策略只输出 16 个独立手指与 grasp score。
  两腕可控，不能擅自固定、删除或混入学生手指观测。
- 学生输入 H=5 的实测手指角及 `q - qcmd`，160 维；输出 17 维。
  `qcmd` 必须是限速器后的最终位置指令；不能替换成 raw target，或暴露机械臂/物体/接触状态。
  积分从旧 qcmd 推进，不能用实测 q 每步覆盖，避免消除接触造成的跟踪误差信号。
- 保留源文件来源、提交和哈希；源 CanonDex/Botyard 工作区只读。
  仿真伺服增益、质量/摩擦和重力补偿未完成实机标定，不得当硬件参数发布。
- 改任务/控制语义前核对论文记录。行为修改运行 Ruff、pytest 及相关 CPU/GPU 动力学检查。
  在本仓库提交源码、必要资产与记录；脚本演示和训练评估必须明确区分。
- Git 只保留源码、说明、小型配置、审计元数据、必要机器人资产与少量预览图。
  视频/轨迹/数据集/权重/缓存/虚拟环境/日志/下载回放归忽略目录，勿强制加入 Git。
  `assets/meshes/*.obj` 是机器人网格，不能按普通编译产物批量忽略或删除。
  不要推送密钥、`.env` 或本机配置。大型新资产先给出可重复下载方式与校验哈希。
