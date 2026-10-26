# BoyaBlindGrasp

基于 **See to Reach, Feel to Grasp: Learning A Blind Grasp Reflex for Anthropomorphic
Robotic Hands** 的独立实现，机器人采用 **UR16e + Boya V3.2 右手**。

当前已接入公开对象资产、完整 GPU 任务、recurrent PPO 教师与在线 DAgger 学生。
2026-10-26 [恢复配置](configs/verified_support.toml)已采用0.5ms物理/84ms策略周期、
离散接触恢复、刚性比例从动及修正凸面法向，保留79个YCB型号/237尺度变体。
CPU237/237及GPU4096世界完整回合通过本轮验收；计奖边界手物代理重叠峰值0.850mm，
不代表任意动作、所有世界逐子步零穿透。原网格和原质量/惯量保持，
细节见[接触修复与边界](docs/contact_onset_repair_2026-10-26.md)。

GPU0的4096世界教师已按4小时工程预算结束：62更新、8126464交互、累计成功1。
已接入[训练网页与小视频](docs/training_dashboard_2026-10-26.md)：
服务器本机<http://127.0.0.1:8766/>，远程转发8766端口。
可看训练曲线、物体回合指标，并定期或点击录制约10秒的真实训练片段。
作者原环境、完整超参数和精确数据划分尚未公开；仍无收敛盲抓策略、论文性能复现或真机结果。
最新运行阶段与验收记录见[当前状态](docs/status.md)。

倒扣/尺寸与推开后原地动指的原因、独立臂追踪对照，见
[抓取设置与重新接近核查](docs/grasp_setup_and_reacquisition_2026-10-26.md)。
该对照不等于论文原训练条件，也未改变原基线的固定初始估计机制。
新增[可包覆物体的真实抓取与退让对照视频](docs/grasp_recovery_2026-10-26.md)：
糖盒、正放杯的脚本抓取保持超过3秒；苹果/倒扣杯失败同样保留，不称学习策略结果。
[掉落/确认不可达后提前结束](docs/failure_reset_2026-10-26.md)保留为
`failure_reset_candidate.toml`可选功能；尚无实测学习收益，默认恢复原定时回合。
`verified_support.toml`与时限legacy配置逐字节相同，保留普通复位落稳与全对象分布。

实验室部署和接手请先读根目录 [AGENTS.md](AGENTS.md)：先检查并复用服务器已有兼容环境，再安装项目。

控制边界：

- 掌心位姿控制：UR16e 的 6 个关节 + Boya 的 `FAJ3/FAJ1` 两个腕关节，共 8 个自由度。
- 盲抓策略：16 个独立手指关节。4 个末节保留 1:1 从动约束，不输出独立指令。
- 学生：5 帧手指位置与 `q - qcmd`，160 维输入；16 个手指目标与 grasp score，17 维输出。
- 硬件适配：腕部和手指命令合并成 18 关节 Boya 指令；复用 `botyard_ws` 驱动接口。

目标是保留原论文环境（包括桌面），仅替换机械臂与灵巧手及必要接口。
本项目尚未取得作者原始环境；下面是**机器人资产调试场景，使用临时 ROS 桌面**，不作为论文环境验收。
[原环境公开资料核查](docs/paper_environment.md) · [作者官方仿真回放](https://blindgraspreflex.github.io/assets/viser/apple.html)（按需下载，不纳入 Git）

![机器人资产调试场景，使用临时 ROS 桌面](docs/initial_scene.png)

[前臂与安装细节](docs/forearm_detail.png) · [资产、桌面和装配来源](docs/assets.md) ·
[Boya 硬件限制与腕部修正](docs/wrist_limits.md) ·
[物体远离基座后的最新视频](runs/object_placement/object_farther.mp4)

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
`warp-smoke` 只验证并行物理步进；包含掌心控制、观测、奖励和 reset 的入口见下文。
`record` 需要系统 FFmpeg，生成 1920×720 概览＋完整前臂、腕部和手指特写的 MP4 和逐帧 JSON。
视频使用定时脚本：靠近/闭合、空手抬升、返回、张开；不代表学习策略或抓取成功。
网络架构位于 `networks.py`；`learning` 依赖为可选项。

## 对象资产与论文训练链路

数据保存在 `/mnt/public/datasets/BoyaBlindGrasp/`，本机 `datasets` 是指向该目录的 Git 忽略链接。
其他机器可传 `--data-root /path/to/data`。下载清单、上游来源和 SHA-256 在 `references/datasets/`。

- YCB：80 份官方下载包、79 个可用 Google 16k 网格；`076_timer` 官方包为空。
- GraspXL：对象包已按官方 SHA-256 验证；固定抽取 3028 个实例，清单不是作者未公开的原评估列表。
- 全部 79 个 YCB × 3 尺度及 3028 个 GraspXL 原尺度模型均已构建通过；完整策略评估尚未开展。
- DexYCB：现已取得全量包及 01–10 号目录、models/calibration/bop；大小与标签抽查见
  [最新本地核查](references/datasets/dexycb_local_2026-10-22.json)。试验先验已扩展到01–08拟合、
  09验证、10留出；扩大后的Position使用999个拟合帧，仍属待学习验证的试验候选。
  见 [先验覆盖](docs/prior_coverage_2026-10-23.md) 和
  [三模式同等比较](docs/retargeting_modes_2026-10-22.md)。

以下任务命令显式选择 `configs/verified_support.toml`，使用碰撞修复、验证支撑姿态和
连续2秒的位姿验收，并启用双侧真实表面覆盖判定。新旧覆盖模式的checkpoint拒绝混用。
该配置用每变体一个稳定倾角加随机yaw，属于重建环境适配，
不代表作者未知的reset分布。`configs/reproduction.toml`仍保留历史mesh_frame/legacy路径。
GraspXL需要独立建立其支撑姿态清单；YCB清单不能直接用于其泛化评估。

```bash
# 可重复下载；大型数据不纳入 Git。
.venv/bin/python -m boya_blind_grasp.datasets \
  --root /mnt/public/datasets/BoyaBlindGrasp \
  --catalog references/datasets/ycb_google16k.json
.venv/bin/python -m boya_blind_grasp.datasets --dataset archive \
  --root /mnt/public/datasets/BoyaBlindGrasp \
  --catalog references/datasets/graspxl_sources.json
.venv/bin/python -m boya_blind_grasp.graspxl \
  --data-root /mnt/public/datasets/BoyaBlindGrasp --count 3028 --seed 0

# 学习环境的已验证依赖快照；不是作者锁定版本。
.venv/bin/python -m pip install -r requirements-learning-lock.txt

# 完整设备任务的脚本检查，和策略训练分开。
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m boya_blind_grasp.train task-smoke \
  --config configs/verified_support.toml \
  --objects 013_apple 025_mug --scales 1 --worlds 8 \
  --seconds 5 --output runs/task_smoke

# 正式先验尚未批准：这里显式选择无先验消融，只作链路诊断。
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m boya_blind_grasp.train teacher \
  --config configs/verified_support.toml \
  --objects 013_apple 025_mug --scales 1 --worlds 8 --iterations 1 \
  --no-prior-ablation --output runs/teacher_check
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m boya_blind_grasp.train student \
  --config configs/verified_support.toml \
  --objects 013_apple 025_mug --scales 1 --worlds 8 --iterations 1 \
  --checkpoint runs/teacher_check/latest.pt --output runs/student_check
```

正式带先验训练需使用真实 DexYCB 重定向结果，通过 `--prior` 提供经审计的 Boya PCA。
本机扩大后的Position候选为 `runs/prior_coverage_20261023/position_rank6.npz`；该文件不随Git发布，
新机器需要根据先验覆盖文档重新生成或取得对应运行产物。
训练入口默认 8 worlds 便于诊断；论文目标 4096 写在配置中，需明确传 `--worlds 4096`。
小批 checkpoint 不代表训练收敛；评估单独使用 `train evaluate`，30 秒窗口、10 cm 内持续 2 秒。

[实现与验证详情](docs/reproduction.md) · [当前恢复配置](configs/verified_support.toml) ·
[历史重建配置](configs/reproduction.toml) · [独立CPU抓取基线](docs/cpu_grasp_baseline_2026-10-24.md)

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
- [当前服务器环境与交接](AGENTS.md)
- [当前复现链路、数据与已验证边界](docs/reproduction.md)
- [第三方资产来源与许可状态](THIRD_PARTY_NOTICES.md)

论文：[arXiv:2609.31323](https://arxiv.org/abs/2609.31323) ·
[项目网站](https://blindgraspreflex.github.io/)。本仓库不是作者官方源码。

Git 不包含虚拟环境、数据集、权重、运行轨迹、视频和下载回放；服务器可用上面的命令重新生成预览和视频。
必要的机器人 STL/OBJ/DAE 与来源元数据随仓库保留。
