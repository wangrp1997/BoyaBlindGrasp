# 论文复现实现与服务器验证

2026-10-25：全对象静置恢复已接入独立配置 [`configs/verified_support.toml`](../configs/verified_support.toml)。
CPU237/237、Warp两组4096复位及新seed后续5 s保持通过；初始朝向分布适配、来源和边界见
[恢复报告](object_rest_recovery_2026-10-25.md)。历史默认配置继续用于旧实验重放。

2026-10-25：默认reset已按用户要求改为连续2 s、0.5 mm/0.5°的位姿窗口，速度仅作诊断。
新模式与旧checkpoint隔离；support_v1下4096世界实际3942通过、154未过，未启动训练。
Isaac匹配箱体桌面对照也有两个瓶子持续运动，暂不整体迁移。见
[实现、完整验证与跨后端比较](pose_settling_backend_comparison_2026-10-25.md)。

日期：2026-10-21。目标是保留论文非机器人设置，只把机器人替换为 UR16e + Boya V3.2。
已按 [原论文](https://arxiv.org/abs/2609.31323v1) 接通对象、任务、GPU 控制、教师 PPO、
在线 DAgger 和独立评估；当前完成的是实现及数值检查，未完成策略收敛和抓取性能复现。

最新补充（2026-10-22）：[完整状态腕部故障诊断与修正](wrist_dynamics_2026-10-22.md)。
限位时间常数现为 2 ms、约束版本 2，物理步长仍 1 ms；完整回归 89 passed、3 条已有 Warp 告警。
64-world 两组随机轨迹各 10.08 s 和真实无先验 PPO 8192 transitions/64 个完整回合均实际腕角
最大越限 0°，成功数均为 0；实际速度尖峰仍需核查。以下腕部版本 1 及更早结果保留作历史。

2026-10-21 腕部补充核查发现，旧苹果诊断虽命令限幅正确，实际 FAJ1 曾越过 −15° 下限到 −40.064°。
已依据 `~/ros2_botyard` 的 gs_s1/V3 描述修正两腕数值约束，并增加实际角度检查。
**腕部修正后 38 项测试（含 CUDA）通过；新 10.08 s 视频逐物理步未越限。**
当时腕部模型还完成四对象 8 worlds × 5.04 s GPU 诊断，逐物理步最大越限 0°。
来源、范围与 [新视频](../runs/wrist_limit_audit/wrist_checked.mp4) 见 [腕部限制记录](wrist_limits.md)。
下文的 31 项测试、大批检查和微小训练保留为修正前历史，不能代替当前腕部模型的验证；
修正前 checkpoint 因约束版本不同会被拒绝加载，需要重新生成。

2026-10-22 早前完成论文控制/奖励语义核对与 CPU/GPU 反例验证；当时完整回归为
**40 passed、2 条 Warp 类型转换告警**，见 [方法复核记录](paper_alignment_2026-10-22.md)。
本轮没有修改奖励、控制或训练算法，也没有启动正式训练。

随后完成机器人预抓/DLS 与接管时机校准、DexYCB 缺失标注过滤，最终 **51 项测试（含 CUDA）通过**。
12 个对象尺度 CPU 诊断与 8-world GPU 检查均完成，但杯/瓶推动、部分自碰撞和闭合失败仍在。
详见 [预抓校准与最新视频](pregrasp_calibration_2026-10-22.md)。

## 忠实性与尚不可验证项

原始 PDF 已重新下载，SHA-256 为
`87d802ff1e95e39a6b589eb04e0ffd4139f69c2cf9e75671491744164830dbd5`，
与 `paper_source.json` 相符。作者网站仍为 Code Coming Soon；未取得作者原始 MJCF 或训练配置。
因此新任务标记为 `scene_role=paper_based_reconstruction`、`original_paper_environment=false`。
旧 `env.py` / `cli rollout` / `cli record` 仍是 ROS 机器人诊断入口。

| 内容 | 当前对应与限制 |
| --- | --- |
| 学生 Eq. 3 | 仅 5 帧实测手指角和 `q-final_qcmd`，按时间从旧到新、先角度后误差；160 维。无腕、臂、物体、接触输入 |
| 策略动作 | 16 个独立手指目标 + grasp score；两腕由 8 轴掌心控制管理；不固定两腕 |
| 教师 / critic | 21 个手连杆接触、掌心系物体位置、16 手指角，40 维；critic 再加物体世界位置和速度，46 维 |
| 姿态先验 Eq. 1 | beta=0.5；已有冻结子集上的试验先验；全量 DexYCB 已补齐，正式先验尚未批准 |
| 指令 Eq. 4 | 从旧 qcmd 按旧指令速度积分，再算新速度；接触阻挡不会消除跟踪误差 |
| 伺服 Eq. 5 | 位置及指令速度跟踪、重力补偿；补足 MuJoCo 位置执行器缺少的 `kd*qdotcmd`，总伺服力保持原限幅，ctrl 仍为最终 qcmd |
| 控制模块 | CPU 与 CUDA 的 8 轴 SE(3) DLS、固定掌心系 reach 偏移、固定 home 上方 lift 目标、engage 预抓、可逆迟滞 FSM |
| 奖励 Table I | CAD 内表面加权接触、从落稳高度起算的截断抬升、目标附近保持，按控制时间积分；不额外添加动作或能耗惩罚 |
| PPO | actor / critic 独立 GRU256 + ELU MLP(256,128,64)；循环序列和 reset mask、非对称 critic、时间截断 bootstrap |
| DAgger | 学生实际执行；冻结教师在学生访问状态上输出标签，维护教师 RNN；全部 17 维动作 MSE，含 score |
| 时间与评价 | nominal 训练 10 s、评估 30 s；目标 10 cm 内连续 2 s；统计重试次数和成功/超时时间 |

仍缺作者桌面 MJCF/接触参数、精确对象与 split、尺度列表、质量/碰撞分解、奖励及连杆权重、
随机化范围、PCA rank、PPO 超参、动作分布/缩放、阈值/预抓/偏移/增益等。
这些数值在 `configs/reproduction.toml` 中明确作为工程设定，不能称“其余全部与作者相同”。
当前桌面沿用用户指定 1.4 × 1.4 m、高 0.6 m 的 ROS 调试桌面；获得原环境后应替换。

Boya mimic 适配采用 **1 ms × 84 步**，保持论文 84 ms 策略周期；原文是 4 ms × 21 步。
完整策略周期会使物理末帧到达 10.08 / 30.072 s；奖励只积分到 nominal 截止时刻，
成功保持逐 1 ms 计数，超过 10 / 30 s 的状态不能补记成功。
这项时限取整属于当前实现约定，不能声称作者采用同一方式。

## 数据准备与来源

2026-10-22 已重新实查共享目录并校验全部 YCB 下载包/网格、3028 个 GraspXL 网格和完整 19.78 GB
GraspXL 对象包 SHA-256，均与已记录校验值一致。[本次核查](../references/datasets/local_audit_2026-10-22.json)。
DexYCB 随后已由镜像补全 127,611,213,470 字节全量包，01–10、models/calibration/bop 目录均存在。
下载器报告完整 SHA-256，本次独立核对大小并抽查每受试者一帧，含两帧全 -1；
未重哈希整个大包或逐文件完整验收。[最新本地核查](../references/datasets/dexycb_local_2026-10-22.json)。
既有实验仍使用冻结的 07–10 子集，缺失帧过滤保留；已拟合试验先验，正式 Boya PCA 尚未批准。
本地 79 个 YCB 和固定抽取的 3028 个 GraspXL 实例
尚不能等同于作者的 78/3028 原始评估清单。

共享数据目录 `/mnt/public/datasets/BoyaBlindGrasp`；本仓库 `datasets` 为忽略的本机链接。
换机器时使用 `--data-root`。下载器、来源 JSON、校验清单随源码保留；数据和权重不入 Git。

| 数据 | 已取得内容 | 边界 |
| --- | --- | --- |
| YCB | 官方 Google 16k 共 80 个压缩包，569367894 bytes；79 个可用网格及纹理 | `076_timer` 官方包为空；79 不是论文未公开清单中的 78 |
| GraspXL | 官方对象包 19776001955 bytes，完整 SHA-256 校验；固定 seed=0 的 3028 个几何实例已抽取 | 从三个尺寸组的 450862 个实例抽样；与作者原始 3028 个列表不保证相同 |
| DexYCB | 已取得全量包及 01–10/models/calibration/bop 目录 | 归档哈希来自下载器报告，本轮只核对大小和十帧标签；正式 PCA 未批准 |

GraspXL 对象包 SHA-256：`d4f2948df64455d6e8eb4ebb71cd3940287e802f9aca937114a2683261d0e0bf`。
来源、逐网格哈希及固定选择列表在 `references/datasets/`；上游 Hugging Face 无法连接时使用镜像，
仍以官方公布的完整文件 SHA-256 核验。YCB S3 multipart ETag 不冒充 SHA-256。
第三方数据许可见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。

网格原始坐标不统一，任务把对象局部参考系平移到网格推算质心；原始顶点文件/方向不改，
每个变体的平移、源哈希、质量来源和碰撞方式写入 checkpoint 元数据。
均匀密度网格质心不是实测物理质心；当前 0.08 kg 标称质量、尺度立方质量缩放、凸包碰撞均为待校准设定，
尤其凸包不能还原杯口等凹部。不要据此宣称作者碰撞模型已经复现。

手部 coverage 根据实际 Boya CAD 最近三角面、接触法向和掌侧方向筛选，拒绝手背与凸包空隙接触。
掌侧方向、2 mm 表面容差、法向阈值及 21 个连杆的单位权重均为公开记录的 Boya 工程适配，需后续校准。

## 入口

下载及最小训练命令见 [README](../README.md)。当前机器已创建独立 `.venv`，没有改动其他项目环境。
CPU 参考后端可用 `--backend cpu`；设备后端默认 Warp，当前服务器用 `CUDA_VISIBLE_DEVICES=1`。

```bash
# 完整设备任务；先小批，再扩大 world 数量。
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m boya_blind_grasp.train task-smoke \
  --objects 013_apple 025_mug --scales 1 --worlds 8 \
  --seconds 5 --output runs/task_smoke

# 真实 DexYCB 解压到目录后；rank 6 是显式示例，不是已知论文 rank。
.venv/bin/python -m boya_blind_grasp.prior retarget --help
.venv/bin/python -m boya_blind_grasp.prior fit --help

# 正式教师需 --prior /path/to/audited_boya_prior.npz。
# 只有显式无先验消融才允许省略真实 PCA。
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m boya_blind_grasp.train teacher \
  --objects 013_apple 025_mug --scales 1 --worlds 8 --iterations 1 \
  --no-prior-ablation --output runs/teacher_check
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m boya_blind_grasp.train student \
  --objects 013_apple 025_mug --scales 1 --worlds 8 --iterations 1 \
  --checkpoint runs/teacher_check/latest.pt --output runs/student_check
.venv/bin/python -m boya_blind_grasp.train evaluate \
  --objects 013_apple 025_mug --scales 1 --backend cpu --worlds 1 --episodes 2 \
  --checkpoint runs/student_check/latest.pt --output runs/evaluation
```

不带 `--objects` 时使用清单全部对象；默认训练尺度为 0.8、1、1.2，泛化 GraspXL 默认原尺度。
CLI 默认 8 worlds；`--worlds 4096` 才启用论文目标规模，配置中的目标规模不等于已完成该规模训练。
检查点包含权重、优化器、配置、对象来源/尺度/参考系、先验及进度；当前没有完整训练续跑入口，
不要把保存模型误称为保存全部仿真与随机数状态。修改对象参考系后会拒绝旧 checkpoint。

## 服务器实测

解释器 `/home/wangrenpeng/BoyaBlindGrasp/.venv/bin/python`，Python 3.12.14；
MuJoCo / MuJoCo Warp 3.16.0、Warp 1.18.0、NumPy 2.5.4、Torch **2.14.1+cu130**。
两张 RTX PRO 6000 Blackwell Server Edition，driver 580.159.03；本次使用物理 GPU 1。
核心锁文件 `requirements-lock.txt`，可选学习依赖快照 `requirements-learning-lock.txt`；不是作者版本锁。

| 检查 | 实测结果与适用范围 |
| --- | --- |
| Ruff / pip check | 通过；无破损依赖 |
| 修正前测试（含 CUDA） | `31 passed in 17.08s`；覆盖实际 CPU PPO/DAgger、GRU mask、时间截断、学生隔离、CAD 正反面、CPU/GPU DLS、部分 reset 等 |
| 全部 YCB 构建 | 79 对象 × 3 尺度，共 237 个变体；保留机器人 24 执行器、两腕与 4 个从动约束 |
| 全部 GraspXL 构建 | 固定 3028 个实例全部以原尺度构建通过；仅验证网格/模型兼容，尚非完整 3028 对象策略评估 |
| CPU 苹果脚本 5.04 s | 最多 4 个对象接触连杆、4 个合格内表面接触；机器人碰桌穿透 0、数值警告 0；不是学习抓取 |
| GPU 容量 | 64 / 512 / 4096 worlds：各完成落稳 reset 和 84 ms 完整控制/物理/观测/奖励一步，状态有限，无容量检查报错 |
| GPU 多对象接触 | 512 worlds × 5.04 s（60 策略步），4 个真实对象 × 3 尺度；状态有限，最多 8 个合格内表面接触连杆，无容量检查报错 |
| 教师最终链路检查 | 8 worlds、4 对象 × 3 尺度，1 次 PPO 更新 / 64 transitions；无 PCA 消融；生成 checkpoint |
| 学生最终链路检查 | 学生执行 64 transitions，在线教师标注后更新；全动作 MSE 约 0.00446；教师仅为上述微小检查点 |
| 独立评估 | 微小教师 YCB 2 局、学生 GraspXL 2 局，均 30 s 超时、0 成功；只验证评价流程，不构成性能基准 |

测试命令：

```bash
CUDA_VISIBLE_DEVICES=1 BOYA_TEST_CUDA=1 .venv/bin/python -m pytest -q
.venv/bin/python -m ruff check .
.venv/bin/python -m pip check
```

日志、模型与逐项命令位于忽略目录 `runs/reproduction/`：
`full_pytest.stdout.txt`、`cpu_task_probe.json`、`all_ycb_compile.json`、`all_graspxl_compile.json`、`final_validation_jobs.json`、
`final_teacher/`、`final_student/`、`final_teacher_eval/`、`final_graspxl_eval/`、`capacity_{64,512,4096}/`、`contact_512/`。
小型 [验证元数据](../references/reproduction_validation_2026-10-21.json) 随仓库保留，
包含这次源码哈希、实际版本、逐项命令、数值检查与评估结果；大型日志和权重仍留在忽略目录。
4096-world 容量检查仅一个策略周期、12 个对象尺度变体；512-world 接触脚本也仅 5.04 s，
不代表全对象 4096-world 长期接触稳定或训练吞吐。512-world 检查记录的任务循环墙钟约 397.5 s；
该机器有共享 GPU 工作负载，不能当作独占设备吞吐或作者 4 GPU-hours 训练耗时的对比实验。
首次编译、图捕获、其他用户 GPU 负载均影响墙钟时间；未给出稳定训练加速比。
GPU 子步使用注册了 Warp 分配器的 CUDA graph；局部 reset 验证不会改变其余 world 的积分状态。

**旧视频记录，已被腕部修正版替代，不再用于硬件范围验证。**
可查看 [真实 YCB 苹果接触诊断视频](../runs/reproduction/ycb_apple_contact.mp4) 和
[3 秒双视角画面](../runs/reproduction/ycb_apple_contact_090.png)。
视频为 5 s、1920×720、30 fps、150 帧，已完整解码验证；物理运行 5.04 s，无数值警告。
这是定时接近/闭合脚本，保持 score=0，显示真实对象与手部接触，不是学习策略或抓起成功。
逐帧对象位置和来源在同名 JSON；视频 SHA-256
`10ef931aca2db3740cf85bf8443723db4f4090cfeaf4bf2e30f4aa0c8e3961cf`。

## 下一步

2026-10-23 最新默认为 `command_margin`：掌心 DLS/指令积分使用同一配置，腕指令保留既有
2° 限位 margin；原手指指令、score、PD 与物理模型保留。
已完成 79 YCB×3 尺度、4096 worlds 四次 PPO 更新与每世界一完整回合、逐子步腕角越限 0°；
完整 CPU/CUDA 回归 115 passed。腕速峰值 21.39 rad/s、mimic 0.313 rad 仍明显，
尚无学习抓取成功或完整硬件响应验收。详见[掌心控制修正](palm_command_candidate_2026-10-23.md)。

1. 从 reset 的腕速对照与糖盒脚本归因已完成；独立复算与验收边界见
   [2026-10-23 接手复核](handoff_review_2026-10-23.md)。保持默认动力学，
   使用已扩大至 01–08 拟合的试验先验，开展 Position/Vector/无先验的等预算教师比较。
   监测实际腕角、速度、mimic 和穿透，不以定时脚本成功抓起物体为学习前提。
   先验覆盖见 [覆盖扩大](prior_coverage_2026-10-23.md)，模式比较见
   [三模式比较](retargeting_modes_2026-10-22.md)。
2. 校准预抓/掌心偏移、掌侧 CAD 筛选和多对象可达性；补足真实质量/碰撞分解与对象排除理由。
3. 保持全对象/4096 worlds 规模，检查更长轨迹中的手部接触、mimic、容量和 reset 成本，
   再扩大带先验教师学习预算与独立多种子评估。
4. 教师有有效抓取表现后再训练 DAgger，评估全部固定对象与重试/耗时；论文原清单未公开时单独报告。
5. 继续跟踪作者原始环境/参数发布，逐项消除非机器人差异；实机前完成响应/延迟/力限标定及 QP 控制。

当前未取得收敛策略、学习抓取成功证据、Ferrari–Canny 指标或实机结果。
论文 96% / 95% 与本仓库无关；不能由测试通过、脚本接触或小批 MSE 推导复现成功。
