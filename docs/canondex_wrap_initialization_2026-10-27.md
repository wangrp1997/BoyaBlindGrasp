# CanonDex 包络姿态初始化候选

用户希望借用五指握手势，让拇指与其余手指更容易形成包络。当前已经使用
DexYCB→Boya 的 Position rank6、beta=0.5 PCA；新增的是**可选的教师初始化**，
属于原论文 PCA 之外的 Boya 适配。尚未证明提高学习速度或成功率。

## 来源与接法

只读核对 CanonDex 提交 `8570fe22ae59b6ab3f6500556f950efd9a2061ef` 的
`assets/gestures/boya/adaptations/five_finger_wrap.json`，SHA256
`a69364df33574e1de8f3f9e5045a150159e58338d44f4bb93cdb3d5d00a27724`。
本地源文件与该提交内容一致；该工作区有其他未提交工作，本轮未修改它。
提取16主动手指的命名角度到 `configs/gestures/canondex_five_finger_wrap_v1.json`；
不使用腕角，不把四个mimic当主动输出。原模板是已确认的空手初始化姿态，未验证物体抓取成功。
研究接触包的语义是拇指对向、四指内侧包覆、掌面可承托；本候选只借用角度，未移植接触标签。

采用 `configs/canondex_wrap_initialization_candidate.toml`，与
`finger_limited_velocity_v2_candidate.toml` 的有效配置只有新增初始化字段的区别。

1. 从现有张手姿态向模板插值85%，作为较开放的包络目标；85%是本轮几何诊断后的工程选择。
2. 保留原PCA。设其混合为 `A*q+c`，在原解码角度范围内求
   `min ||A*q+c-q_wrap||²`。解码范围内留0.5°余量，避免tanh饱和；不改任何实际角度或限位。
3. 把求得的q反解成初始logits，设置教师最后一层16手指的bias，初始这16行weight置0。
   这些参数全部可训练，仍独立输出16个关节；score行、critic、GRU、log_std保持原初始化。
4. 在线仍使用原解码→PCA→engage→持续qcmd限速积分。未engage时张手；
   未加新的包络奖励、score标签、推动惩罚或物体几何输入，学生仍为160输入/17输出。

这是起点偏置，不是永久吸附到一组角度的控制器。训练可以张开、改变单指角度或离开模板。
检查点保存实际初始化记录；加载训练权重和在线DAgger无需CanonDex工作区或模板JSON。
不带初始化字段的路径逐位保留原始随机网络初始化；原默认配置未切换。

## 直接移植的问题与几何诊断

直接把完整模板送进PCA，THJ1由50.17°变成26.97°，最大单关节变化23.20°。
在原解码范围内补偿完整模板，仍存在无法消除的姿态残差，并出现约3.27mm的空手自相交，
因此未采用完整闭合版本。85%较开放候选相对其插值目标最大残差5.75°、RMS1.47°，
属于近似包络初始化，不能称精确恢复源模板。

`scripts/audit_wrap_initialization.py` 使用同一已冻结PCA和seed0，检查原生手部碰撞网格。
动作分布probe为相同256组独立高斯logit噪声，log_std=-0.5，保留score采样。

| 几何检查 | 原随机初始化 | 85%包络初始化 |
| --- | ---: | ---: |
| 初始均值目标的自相交 | 0mm | 0mm |
| 按原限速积分6s，每10ms检查的最大自相交 | 0mm | 0mm |
| 256个带噪目标，自相交超过2mm | 125 | 92 |
| 带噪目标最大自相交 | 17.07mm | 14.37mm |
| 带噪score超过0.75 | 6 | 6 |

**这些是人为施加的目标角度和指令路径，不是实际物理穿透，也不是成功率。**
尚有92个带噪目标超过2mm，不能声称探索姿态已经全部合理。
初始均值和路径不相交，也不代表接触物体后不会受阻，或所有物体都适合包络。

![四种姿态、两个视角；静态施加姿态，不是物理抓取](figures/canondex_wrap_initialization_2026-10-27.png)

运行记录为 `runs/canondex_wrap_initialization_20261027_v2/`。
首次v1仅因预览函数名称错误未完成出图，证据保留；v2完整结束。
离线诊断不筛除对象、不改拟合数据、不修改PCA或物理参数。

## 同预算PPO运行对照

GPU0顺序执行普通初始化、包络初始化；两组seed0、237世界、4更新、各30,336交互。
完整对象库均保留79型号/237变体；本轮完成回合实际覆盖75型号/153变体，不是237变体穷举。
有效配置除新增初始化字段外完全相同，运行时源码、训练脚本和物理资产哈希相同。
原严格reset与失败终止保留，prepared reset缓冲均关闭；没有加载此前策略权重。

| 指标 | 普通初始化 | 包络初始化 |
| --- | ---: | ---: |
| 完整回合/成功 | 237 / 0 | 237 / 0 |
| 掉落/不可达 | 1 / 0 | 1 / 0 |
| 平均每步reward | 0.01776 | 0.01624 |
| 平均边界覆盖值 | 0.21245 | 0.19383 |
| 有效保持比例 | 0 | 0 |
| 边界手指实际速度峰值 | 1.617rad/s | 1.782rad/s |
| 边界手指角度越限峰值 | 6.248° | 6.244° |
| 边界mimic误差峰值 | 0.000581rad | 0.000428rad |
| 逐物理步腕角越限 | 0° | 0° |

两组均按预算正常结束、所有指标有限，防追推错误engage/lift统计均0。
手指速度/角度/mimic为84ms边界检查，不冒称逐子步峰值；受载软限位的历史验收边界未改变。
没有在本对照中逐子步重做接触力分解或实际穿透审计。
共享GPU含启动/编译的总耗时分别209.18s和201.28s，不用于比较算法速度。

**本轮没有显示学习收益，候选的覆盖值和reward也没有优于普通初始化。**
每组仅约一回合时长、一个seed，既不能证明长期更差，也不能因静态手形改善宣布加速。
两组运行均已退出，正式长预算与学生未启动；默认配置未切换。
记录目录 `runs/wrap_initialization_{baseline,candidate}_237_20261027_v1/`；
各有实际初始化JSON、metrics、逐变体结果、配置/资产/源码哈希及检查点。
完整审计见 `references/canondex_wrap_initialization_2026-10-27.json`。

## 验证与复跑

新增回归验证：PCA补偿的可达/不可达目标、命名模板、16手指可训练梯度、score/critic/GRU
原始参数保留、缺字段初始化逐位一致，以及PPO更新、检查点和学生在线DAgger。
完整CPU/CUDA回归 **279 passed，23条已有Warp转换RuntimeWarning，412.43s**；Ruff通过。
测试通过仅说明实现运行正确，不构成学习速度或抓持效果结论。

```bash
MUJOCO_GL=egl .venv/bin/python scripts/audit_wrap_initialization.py \
  --prior runs/prior_coverage_20261023/position_rank6.npz \
  --output runs/NEW_wrap_geometry

CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/train_full_ycb.py \
  --config configs/canondex_wrap_initialization_candidate.toml \
  --data-root /mnt/public/datasets/BoyaBlindGrasp \
  --prior runs/prior_coverage_20261023/position_rank6.npz \
  --output runs/NEW_wrap_pilot --worlds 237 --iterations 4 \
  --finger-drive-pilot --max-hours 0.15 --prepared-reset-worlds 0
```

正式长预算与实验驱动的现有限制保留。检验是否加速学习需要匹配预算、多个种子、
独立评估成功率和达到有效保持所需交互数；不能由手势看起来更像抓握推断。
