# 碗盘边缘接近与叉子捏取：独立物理验证（2026-11-01）

> 本文是预设手指动作的物理可抓性诊断，未使用教师。真正冻结教师的后续结果见
> `docs/frozen_teacher_rim_evaluation_2026-11-01.md`；其中碗、盘、叉的有限测试未成功。

正放碗的边缘接近已证明局部抓持可行：同状态、同手指动作下，居中接近最多抬高
10.733 mm、连续有效保持 0 s；边缘接近抬高 155.996 mm，连续保持 3.963 s。
倒扣碗、盘子正反面、叉子正反面在本轮有限候选与脚本下均未通过保持。
这些失败不能证明物体不可抓，也不能单独证明教师为何失败。

## 试验范围与成功定义

- 当前多姿态正式配置 `configs/lift_reward_multistable_formal.toml`，名义尺度 1.0。
- 碗、盘、叉各测试目录中两个稳定支撑面；固定目录偏航，不额外随机位置、质量或增益。
- 24 个水平接近几何候选；另外 40 个倾斜/侧转候选；糖盒 1 个正对照候选。
- 实际完成 11 对、22 段物理执行：糖盒 2 段、基础物体 12 段、倾斜补测 4 段、
  预成形补测 4 段。倾斜搜索只选有几何候选的正放盘/叉子第一面做动力学测试。
- 每对复制完整 MuJoCo integration 状态、控制器、任务、历史和 RNG，初始状态 SHA256 相同；
  手指原始动作完全相同，只更换脚本给出的掌心位置/朝向。
- 使用当前 `PaperTaskEnv.step` 的真实控制通路、limited_velocity_v2 原生速度驱动、
  qcmd 限速与 Position PCA rank6/beta0.5；没有使用旧位置驱动诊断脚本的手动仿真循环。
- 每段约 18.312 s，含接近、下降、闭手、加握、抬升、保持；逐 0.5 ms 观察接触与状态。
- **本轮成功**：相对自己的初始高度抬起至少 10 cm、在初始位置上方 15 cm 的目标 10 cm 内，
  同时存在正接触力的手物接触且无正接触力的物桌接触，连续至少 2 s。
- **本轮不是论文固定高目标成功率**：目标是上述物体相对 15 cm 抬升，未使用生产固定高目标。
  动作为物体专用脚本，并显式激活手指，不是教师/盲策略输出，也不验证自主 score 决策。

## 基础动力学结果

下表每项来自一对同初始状态对照；“保持”采用本轮上述定义。

| 物体/支撑面 | 居中最大抬升 / 保持 | 边缘或柄部最大抬升 / 保持 |
| --- | --- | --- |
| 糖盒正对照 | 146.012 mm / 3.841 s | 148.490 mm / 3.884 s |
| 倒扣碗 pose0 | 0.031 mm / 0 s | 0.106 mm / 0 s |
| 正放碗 pose1 | 10.733 mm / 0 s | **155.996 mm / 3.963 s** |
| 倒扣盘 pose0 | 0.007 mm / 0 s | 0.203 mm / 0 s |
| 正放盘 pose1 | 0.127 mm / 0 s | 0.367 mm / 0 s |
| 叉子 pose0 | 0.109 mm / 0 s | 19.820 mm / 0 s |
| 叉子 pose1 | 1.290 mm / 0 s | 1.108 mm / 0 s |

正放碗的保持段：拇指、食指、中指末节持续接触，保存的 151 个保持采样均无物桌接触，
总法向接触力约 22.55–22.91 N，末帧仍抬高约 155.65 mm；本分支无手桌正接触力。
不能将此推广为只需两指或所有尺度/偏航都可抓。

## 开手路径是一个独立限制

几何拟合只检查终点闭手姿态，不保证开手下降的可执行性。用相同掌心目标检查完整手部碰撞网格：

| 基础候选 | 开手最低点相对桌面 | 闭手最低点相对桌面 |
| --- | --- | --- |
| 倒扣碗 | −15.78 mm | +1.17 mm |
| 正放碗 | +12.77 mm | +32.66 mm |
| 倒扣盘 | −22.47 mm | +0.57 mm |
| 正放盘 | +1.74 mm | +16.17 mm |
| 叉 pose0 | −24.56 mm | +0.96 mm |
| 叉 pose1 | −24.71 mm | +1.50 mm |

负值是**目标姿态的几何桌面相交量**，不是动力学实测穿透量；受桌面阻挡时手通常达不到该目标。
最低点均为拇指末节。基础倒扣盘与叉 pose0 分支实际出现手桌接触。

补测把手指预成形动作提前到下降之前，仍经原 qcmd 积分与 PCA，不改实际 qpos/qvel：
倒扣盘与叉 pose0 的边缘分支手桌正接触力峰值均降至 0；盘仍未抬起，叉短暂抬高
18.242 mm 后未保持。故路径冲突是真实可改善的一项，但不是本组失败的充分解释。
额外倾斜进指的正放盘与叉 pose0 两对也未成功，其中边缘分支最大抬升分别 0.057 mm 与 0.005 mm。

## 可以据此决定什么

1. 正放碗值得增加可选边缘接近候选，随后做冻结教师同状态对照；本次尚未把候选接入 CPU/Warp 生产控制。
2. 盘子和叉子需要联合检查开手/预成形路径、拇指对指位置、闭合方向、物体被推移后的接触位置与抓持力。
   只改中心偏移或仅保证闭手终点有接触，不能据此预期抓稳。
3. 叉子的有限两指候选失败仍不足以认定尺寸导致物理不可抓；未进行全角度、全手势、全尺度搜索。
4. 当前教师训练保持原控制/奖励；不能把脚本物理正例记到教师训练或独立评估成功率。

## 验证与运行隔离

22 段保存轨迹时间递增且 qpos/qvel 全有限，11 对初始完整状态哈希一致；执行后未改物体姿态、
速度或外力，物体外加力/力矩逐子步断言通过。逐子步腕角越限 0°；本组手物碰撞代理最大深度
0.0992 mm、实际手指峰速 1.586 rad/s。此为本组记录，不保证原 CAD 的全局零穿透或真机标定。

正对照糖盒两分支均成功。Ruff、源码语法检查及保存数据审计通过；本轮仅新增独立脚本，
无生产实现改动，未重复全量 CPU/CUDA 回归。

诊断结束时当前教师 57 个受监控运行文件哈希全部不变。单姿态教师已正常完成 2000 更新；
多姿态教师仍运行，快照 1444 更新，无诊断导致的暂停/重启。无新学生任务。

## 证据与复现

- 机器可读审计：`references/rim_pinch_validation_2026-11-01.json`。
- 完整候选、逐阶段结果、接触采样、模型与 qpos/qvel：`runs/rim_pinch_validation_20261101_v1/`。
- 正放碗实录：`runs/rim_pinch_validation_20261101_v1/bowl_pose1_comparison.mp4`。
- 盘、叉失败实录：同目录 `plate_pose0_comparison.mp4`、`fork_pose0_comparison.mp4`。
- 小型保持帧：`references/bowl_rim_validation_2026-11-01.jpg`。
- 三份精确执行源码保存在运行目录 `executed_source/`。提交版本只整理格式/导入顺序，
  非导入 AST 与执行版一致、导入集合相同；原始及提交源码哈希均已记录。

从仓库根目录执行，确保使用当前实际运行工作树源码：

```bash
export PYTHONPATH="$PWD/runs/collision_memory_workspace_20261029/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python scripts/validate_rim_pinch.py \
  --workspace runs/collision_memory_workspace_20261029 \
  --output runs/rim_pinch_recheck --evaluations 40
.venv/bin/python scripts/search_rim_pinch_tilts.py \
  --workspace runs/collision_memory_workspace_20261029 \
  --output runs/rim_pinch_tilt_recheck --plan-only --evaluations 45
.venv/bin/python scripts/search_rim_pinch_tilts.py \
  --workspace runs/collision_memory_workspace_20261029 \
  --output runs/rim_pinch_tilt_recheck --cases 029_plate:1 030_fork:0 --evaluations 45
.venv/bin/python scripts/validate_rim_preshape.py \
  --workspace runs/collision_memory_workspace_20261029 \
  --input runs/rim_pinch_recheck --output runs/rim_pinch_preshape_recheck
```

训练过程与这些产物分离，权重、数组、模型、视频不提交 Git。小型审计和单张必要证据图随源码保存。
