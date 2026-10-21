# BoyaBlindGrasp

基于 **See to Reach, Feel to Grasp: Learning A Blind Grasp Reflex for Anthropomorphic
Robotic Hands** 的独立实现，机器人采用 **UR16e + Boya V3.2 右手**。

当前版本是可以运行的仿真与控制基础，尚未完成 PPO / 在线 DAgger 训练，也没有训练好的抓取策略。

实验室部署和接手请先读根目录 [AGENTS.md](AGENTS.md)：先检查并复用服务器已有兼容环境，再安装项目。

控制边界：

- 掌心位姿控制：UR16e 的 6 个关节 + Boya 的 `FAJ3/FAJ1` 两个腕关节，共 8 个自由度。
- 盲抓策略：16 个独立手指关节。4 个末节保留 1:1 从动约束，不输出独立指令。
- 学生：5 帧手指位置与 `q - qcmd`，160 维输入；16 个手指目标与 grasp score，17 维输出。
- 硬件适配：腕部和手指命令合并成 18 关节 Boya 指令；复用 `botyard_ws` 驱动接口。

目标是保留原论文环境（包括桌面），仅替换机械臂与灵巧手及必要接口。
作者当前未公开原始环境；下面是**机器人资产调试场景，使用临时 ROS 桌面**，不作为论文环境验收。
[原环境公开资料核查](docs/paper_environment.md) · [作者官方仿真回放](https://blindgraspreflex.github.io/assets/viser/apple.html)（按需下载，不纳入 Git）

![机器人资产调试场景，使用临时 ROS 桌面](docs/initial_scene.png)

[前臂与安装细节](docs/forearm_detail.png) · [资产、桌面和装配来源](docs/assets.md)

## 使用

Python 3.12+。已在本项目独立 `.venv` 安装 MuJoCo 3.16.0、MuJoCo Warp 3.16.0、Warp 1.18.0。
不会更改 CanonDex 或 ROS 工作区环境。

```bash
cd /path/to/BoyaBlindGrasp
source .venv/bin/activate
boya-blind-grasp inspect
boya-blind-grasp rollout --seconds 5 --output runs/cpu_smoke.json
boya-blind-grasp render --view overview --output runs/initial_scene.png
boya-blind-grasp render --view assembly --output runs/forearm_detail.png
boya-blind-grasp record --seconds 10 --fps 30 --output runs/motion_demo.mp4
boya-blind-grasp warp-smoke --worlds 8 --steps 100
pytest
```

`rollout` 使用脚本闭合和定时评分，只用于检查动力学与控制链路；其输出不代表学习抓取成功率。
`warp-smoke` 验证完整模型的并行物理步进，尚不包含 GPU 上的掌心控制、观测和奖励计算。
`record` 需要系统 FFmpeg，生成 1920×720 概览＋完整前臂、腕部和手指特写的 MP4 和逐帧 JSON。
视频使用定时脚本：靠近/闭合、空手抬升、返回、张开；不代表学习策略或抓取成功。
网络架构位于 `networks.py`；`learning` 依赖为可选项。

新机器先按 [AGENTS.md](AGENTS.md) 检查可复用环境；没有合适环境时，从仓库根目录安装：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
# 需要网络训练模块时再安装：
.venv/bin/python -m pip install -e '.[learning]'
```

`assets/` 保存独立快照，运行无需原始绝对路径。`manifest.json` 记录来源提交、源文件哈希和快照哈希。
如要重新导入资产，先选择一个新的输出目录，审查后再替换快照：

```bash
.venv/bin/python -m pip install -e '.[assets]'
.venv/bin/python scripts/import_assets.py --output /tmp/boya-assets-candidate
```

## 依据与进度

- [原论文细节、缺失参数与适配边界](docs/paper_notes.md)
- [Boya 资产选择、驱动接口与待标定项](docs/assets.md)
- [当前完成内容及后续顺序](docs/status.md)
- [环境验证记录](docs/validation.md)
- [第三方资产来源与许可状态](THIRD_PARTY_NOTICES.md)

论文：[arXiv:2609.31323](https://arxiv.org/abs/2609.31323) ·
[项目网站](https://blindgraspreflex.github.io/)。本仓库不是作者官方源码。

Git 不包含虚拟环境、数据集、权重、运行轨迹、视频和下载回放；服务器可用上面的命令重新生成预览和视频。
必要的机器人 STL/OBJ/DAE 与来源元数据随仓库保留。
