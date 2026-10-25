# Boya 从动积分修复与碰撞候选验收

2026-10-25。本轮原数据不改；`configs/verified_support.toml` 已采用通过验收的
`simulation.integrator="discrete"` 与 `mimic_constraint_mode="rigid_ratio_v1"`。
**从动误差在本轮完整接触轨迹内已压到 0.001 rad 内；物理穿透尚未解决。**
分块碰撞保留为独立候选 `configs/convex_mimic_candidate.toml`，未写入默认训练配置。
本环境仍是重建环境，`original_paper_environment=false`。

## 原数据与碰撞表示

重新读取共享 YCB 清单并对全部 79 个原始 `textured.obj` 计算 SHA-256：79/79 与原清单一致。
逐一构建旧碰撞与新代理的全部 237 个变体，原始顶点及全部 `variant.body` 参数逐项完全一致，
包括现有质量、惯量、质心和惯性轴。这里的质量仍是重建配置值，不是声称取得了真实 YCB 质量。
共享数据和其他项目环境未改；CoACD 1.0.7 安装在忽略的独立工具目录，无共享依赖变更。

本地 `downloads/collision_proxies/` 保存派生碰撞网格，原可视网格仍单独保留。
每块单独编译碰撞凸包，显式使用原对象惯量，避免把多个重叠分块的体积相加推算质量。
奖励继续查询原手 CAD 和原对象 CAD；分块几何不能替代原表面证据。
CPU 禁用空槽碰撞，Warp 使用原生按世界的 `geom_dataid=-1` 空网格过滤。
代理最低点用于贴桌初始化；没有新增桌面间隙、固定关节、清零实际速度或删除对象。

CoACD 对 79 个型号产生 3352 个凸块；几何选择后保留 8 个原凸包、71 个分解模型。
原凸包的保留准则为最大尺度 1.2 下，对原表面的采样距离加三角网格覆盖距离上界不超过 2 mm。
这个检查用于选择碰撞表示，没有改覆盖奖励容差；它也不是分解结果的全面误差保证。

## 从动误差根因与已采用修复

取原完整 4096 世界快照中从动误差最大者：world2819、`010_potted_meat_can` 1.2，
FFJ1/FFJ2 偏差 0.2861415 rad。低惯量指节与现有被动阻尼的组合，使该相对坐标的有效惯量
从物理质量矩阵下的约 2.295e-7，变为含一步隐式阻尼时的约 2.586e-5 kg·m²，相差 112.69 倍。
原 `implicitfast` 中，连续约束的加速度与随后隐式速度更新使用的有效度量不同。
本例只把从动约束加硬时，forward 预期相对加速度约 −70595.9 rad/s²，实际一步仅 −685.95；
增加迭代并未解决这种差异。这是我们当前 Boya 参数组合的适配问题，不能推广成所有仿真环境通病。

安装的 MuJoCo/Warp 3.16 已提供官方 `discrete` 积分方式。官方 3.13.0 更新记录
（2026-09-08，提交 `5660353ec`）说明，它在 `M + hD + h²K` 的有效度量中联合求约束和速度更新。
同一真实快照切换后，forward 与实际一步的相对加速度均为 −31992.31217 rad/s²。
复查脚本是 `scripts/diagnose_mimic_integration.py`；这是同状态的一步机制诊断，不是从 reset 抓取成功。

同时把 4 个原 1:1 equality 的阻抗前两项设为 0.9999，保留原 2 ms 恢复时间、4 个被动坐标、
关节范围、物理 1 ms 步长、质量/惯量、armature、PD、阻尼和力矩上限。
它是 URDF 刚性比例关系的数值近似，没有把它说成实测腱绳或齿轮刚度，也没有投影 qpos/qvel。
`configs/reproduction.toml` 保持历史行为；缺少新字段仍按 `implicitfast/urdf_soft_v1` 重放。
新模式进入 metadata、fingerprint 和 checkpoint 校验，旧权重不得静默混用。

## 完整验证结果与采用边界

每条完整 PPO 均使用 GPU0、全部 79 型号×3 尺度、4096 世界、扩大 Position rank6、beta=0.5，
4 更新 / 524288 transitions / 4096 完整回合。全部成功数为 0，进程均已结束。
各分支轨迹与后续策略更新会分叉，下表不是同动作的因果优劣比较。

| 分支 | 逐物理步最大 mimic / rad | 最大腕速 / rad/s | 腕角越限 | 计奖边界被接受手物接触最大深度 |
| --- | ---: | ---: | ---: | ---: |
| 本轮前双侧表面配置（历史） | 0.388676 | 22.12311 | 0° | 13.826 mm |
| 已采用 discrete＋rigid，保留原凸包 | 0.00088704 | 18.26878 | 0° | 5.78162 mm |
| 分块候选，约束容量 2048 | 0.00098038 | 15.33007 | 0° | 8.05042 mm |

已采用结果：`runs/discrete_mimic_ppo_gpu0_20261025_v1/`。没有求解器迭代或容量告警；
全部 524288 个世界×计奖时点的接受标志与生产覆盖计算一致，reward 分项最大重构误差 2.98e-8。
>5 mm 得分接触仍有 1 世界 / 1 时点；仅有这类接触的连杆贡献覆盖奖励约 0.02057%。
计奖边界全部手/物碰撞深度仍达 11.138 mm，物/桌 49.008 mm；不是逐子步深度峰值或无手静置记录。
因此只采用从动修复，不能据此验收物理穿透，也不能宣称教师学会抓取或所有接触下都有误差保证。

分块候选：原姿态准备时 3 个草莓尺度未通过。允许离线准备尝试新的初始朝向后，
最后姿态均来自真实动力学连续 2 s 的 0.5 mm / 0.5° 窗口，237/237 通过。
训练复位仍在最多 5 s 内按同一严格窗口验收，不使用离线更长等待替代训练门槛。
最后完整候选 `runs/discrete_convex_ppo_gpu0_20261025_v3/` 同时通过初始与回合结束后的复位，
约束容量 2048 下无接触/约束溢出和迭代告警，但全部手/物计奖边界仍有 32.648 mm 深接触
（木块 `070-a_colored_wood_blocks` 1.0，world3143，boundary31）。物/桌最大 8.857 mm。
>5 mm 的被接受手物接触为 9 世界 / 14 时点。该碰撞方案**不作为物理穿透已修复的交付**。
后续应保存这个世界的完整接触快照，核查双方真实几何、载荷和实际接触响应。

## 未采用的分支

- 仅提高 equality 阻抗：完整真实接触仍有 0.2064 rad mimic，不能单独采用。
- 把两指节阻尼移到共同坐标：真实 PPO 在 110592 transitions 前后出现 0.796 rad mimic、
  0.721° 腕角越限，守卫拒绝。该实现及配置已移出生产代码，故障源保留在运行目录。
- 把全部接触阻抗设为 0.9999：100 N 压块单例有效；真实 4096 世界却有 1233 次迭代告警，
  被接受深度达 12.243 mm，因此该选项已移出生产代码，默认接触参数保持原值。
- 最初全部使用 CoACD 的复位有 102 个失败；部分保留原凸包后仍有 47 个失败。
  不放宽静止阈值或筛掉对象，使用实际代理最低点和新落稳准备单独复核。
- 分块候选原 512 约束容量出现 9 次 `nefc overflow`。尽管完成回合，也不据其接触结果验收；
  补至 2048 后重新完整运行，结果见前述 v3。

## 检查、重放与本地视频

完整 CPU/CUDA support_v1 回归 **181 passed / 17 条已有 Warp 转换告警 / 154.95 s**；
之后补充原 CAD 映射测试 **1 passed / 2.69 s**。Ruff 通过。
新增测试覆盖同状态积分差异、CPU/GPU 带载一致性、旧模式完全相同身份、模式拒载、
代理空槽与部分 reset、原顶点/惯量保留、代理最低点贴桌、支撑目录的代理哈希绑定及原 CAD 查询。

```bash
CUDA_VISIBLE_DEVICES=0 BOYA_TEST_CUDA=1 BOYA_TEST_COLLISION_KERNEL=support_v1 \
  OMP_NUM_THREADS=2 .venv/bin/python -m pytest -q
.venv/bin/python scripts/diagnose_mimic_integration.py \
  --capture runs/surface_candidate_gpu0_20261025_202721 \
  --data-root /mnt/public/datasets/BoyaBlindGrasp \
  --output runs/new_integration_probe.json
```

实际 PPO 原速四视图：`runs/discrete_mimic_ppo_gpu0_20261025_v1/discrete_mimic_demo.mp4`。
视频由实际逐毫秒状态生成，没有脚本控制或对象轨迹播放驱动物理；保留原随机扰动，成功 0。
配置、进度、数组哈希及失败候选见 `references/discrete_contact_repair_2026-10-25.json`。
官方依据的 URL、本机源码位置与 SHA-256 也保存在同一审计文件。

新克隆不带运行数组、原快照或派生网格。离线构建工具为
`prepare_collision_decomposition.py` → `select_collision_proxies.py` →
`prepare_proxy_support_poses.py`。CoACD 必须单独安装为 1.0.7，并传入 `--tool-path`，不改共享依赖。
重新生成的代理必须重新绑定支撑目录并做全规模验证；准备时可用
`--initial-catalog references/ycb_support_poses_2026-10-25.json` 作为初始朝向，最终姿态仍须真实落稳。
该实验候选不改变当前已采用配置的资产要求。
