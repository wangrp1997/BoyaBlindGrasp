# Boya 离线重定向修正与先验试验

日期：2026-10-22。接续 [关键点与手根对照](landmark_alignment_2026-10-22.md)。
本轮得到可供训练试验的先验，没有取得收敛策略或学习抓取成功结果。
原论文没有公开重定向目标、PCA rank 等细节；以下碰撞项和权重是 Boya 适配。

后续已补 Vector/DexPilot 同等碰撞扫描及掌心参考点诊断，见
[三模式完整比较](retargeting_modes_2026-10-22.md)。本页保留原 Position 消融记录，
不能单凭本页结果宣布三模式中 Position 最优。

## 源码归属与是否需要 fork

**未修改 dex-retargeting 上游源码，也未修改其已安装包。**
`downloads/dex-retargeting` 固定在提交
`3f56141bc8bd2760d5e452e382937269554ebb21`，工作区干净。
已安装的 `optimizer.py`、`retargeting_config.py`、`kinematics_adaptor.py`、
`robot_wrapper.py`、`seq_retarget.py` 与该提交逐文件 SHA-256 相同。
版本与来源保留在 `requirements-retargeting-lock.txt` 和既有第三方声明中。

项目内的 `retargeting.py` 负责 Boya URDF、关节/mimic、目标点与自由根适配；
本轮把目标构造提取为可复用方法，基线数值行为不变。
新增 `retargeting_refinement.py` 在适配层组合一致的目标值与梯度，没有复制或覆盖上游优化器。
运行时机械臂、两腕、16 手指及学生接口均不受离线自由根影响。

当前不需要建立 fork。若需要独立维护 BotyardRetargeting，可把这层适配和验收工具整理为
依赖固定版本 dex-retargeting 的独立包；只有需要直接修改上游内部实现时才有必要 fork。
本轮没有新建、发布或推送仓库。

## 剩余九例并非换初值即可消除

对上轮剩余九例分别使用零姿态、旧解再优化、旧根加张手、旧根加关节中值、扰动旧解五种初值。
再从各自源序列起点读取连续有效帧，共 287 帧，沿序列 warm start。
保持自由根 Position、统一比例 1.0、15 个拟合点、限位、mimic、`ftol_abs=1e-12` 和
300 次求值预算；没有引入新损失。

九例均未消除 >2 mm 穿透；连续帧对应深度约为
2.93、8.63、6.73、13.09、7.91、2.57、5.10、3.33、2.83 mm。
部分初值会落入不同局部解，因此这不能证明问题全局无解；但没有证据支持继续只调整初值。
已抽查 tip 坐标距原 distal CAD 约 1.0–1.7 mm，这不是指腹标定依据，本轮未移动关键点。

## 最小目标改动及固定样本对照

沿用现有碰撞几何、可接触连杆对及排除关系，不调整机器人形状或放宽关节限制。
碰撞项为每个活动 geom 对的负距离平方之和；没有增加正间隙要求。
用 `mj_geomDistance` 的同一距离和 witness 点计算标量及雅可比，显式传播四个 mimic 链。
该导数在特征切换处仍不光滑；两个实际碰撞构型及完整 22 参数目标均通过有限差分检查。
直接使用 MULTICCD 扰动接触点计算同一导数曾出现偏差，因此没有采用该做法。
接口依据 [MuJoCo 官方文档](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-geomdistance)。

对照采用 07/08 号 250 帧拟合、09 号 125 帧验证，15 个序列各 25 帧。
10 号未参与本轮求解、权重或 rank 选择；但早前三模式比较曾检查过 10 号，不能把它称为
整个项目从未使用的测试集。所有条件使用相同目标、初始化/序列顺序、预算和比例 1.0。
预设连续项权重 `1e-4 * mean((q-qprev)^2)`、碰撞项权重 25，单独开关比较。

| 条件 | 拟合收敛数 | 拟合 >2 mm | 验证 >2 mm | 验证最大深度 | 验证拟合点 RMSE 均值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 自由根 Position | 250/250 | 47/250 | 26/125 | 5.366 mm | 5.254 mm |
| 加连续项 | 250/250 | 47/250 | 26/125 | 5.369 mm | 5.255 mm |
| 加碰撞项 | 249/250 | 0/249 | 0/125 | 0.214 mm | 5.301 mm |

碰撞组拟合第 74 号原始样本用尽预算，候选和状态保留，不作为收敛结果纳入 PCA；
没有按碰撞大小删除样本。收敛拟合姿态最大深度 0.432 mm。
验证平均屈曲角 0.399→0.396 rad，源开口 MAE 0.0524→0.0544，
本批收益没有伴随明显的整体张手偏移，但也不是所有姿态语义均准确的证明。
MCP 解剖对应仍未标定，软损失仍允许小重叠。
深度均为 MuJoCo 凸接触代理指标；没有将它当成 CAD 实体交叠深度或物理执行结果。

![人手与三种 Boya 目标对照](retargeting_refinement_2026-10-22.png)

图中前两行是已知反例，末行是碰撞候选在本批验证中的最大深度样本。
真实 CAD 外观与人手目标同时显示；不是抓取成功演示。

## PCA 必须经过实际动作流水线检查

仅用碰撞组 249 个收敛拟合姿态拟合候选，验证 125 帧不参与拟合；
试验 rank=6 在本轮 PCA 比较前固定，另保留 rank 3/9/12 诊断，不宣称这是论文 rank。
使用真实 `PosturePrior.project` 的 beta=0.5 混合，再按运行时限位裁剪，不投影 score。
rank6 的验证混合后 >2 mm 为 0/125、最大 1.100 mm；基线 PCA 为 6/125。
候选 97/125 帧在裁剪前有至少一个关节越界，这也说明必须检验最终流水线，不能只检查 PCA 输入。
裁剪后角度在范围内，不等于没有几何相交。

固定 256 个 `N(0, exp(-0.5)^2)` logits，经真实 `decode_action`、混合和限幅后，
无先验 / 基线 rank6 / 候选 rank6 的 >2 mm 姿态分别为 **156 / 112 / 117**。
这些是预设随机探针，不是训练策略样本或成功率；候选并非在全部指标上优于基线。
论文 Eq. 1 的残差本来允许离开 PCA 子空间，PCA 不能充当碰撞约束。

候选保存在忽略目录 `runs/retargeting_2026-10-22/collision_prior_rank6.npz`，SHA-256：
`d2468cd29179a6973052fdd25caa597dd14904fa3086e3a44b87d8484fe92faa`。
元数据明确 `experimental_only=true`、`formal_prior_approved=false`；默认先验路径未改变。
数据仍只是少数序列和对象，DexYCB 01–06 号标注仍缺，不能称为完整训练分布先验。

## PPO 试验暴露的运行时卡点

已固定四对象、原任务/奖励、beta=0.5、两 seed 的等预算对比协议；
计划每组 64 worlds × 32 steps × 16 iterations。
在候选组运行之前，无先验 seed0 两次启动均触发实际腕角故障：首次约 0.576°，
保存动作的第二次启动约 1.010°。后者仅完成两次 PPO 更新、4096 transitions，
第 65 个策略步中断，尚无 episode 完成。
这不是先验组相对无先验组的实验结果，不能从它得出训练收益或抓取性能结论。

故障检查保持 0.5° 容差，未放宽硬件角度范围、忽略异常或逐步裁剪 qpos。
65 步实际 actor 动作和故障状态已保存；2 ms 数值限位候选重放通过全部 65 步、
逐物理步记录最大越限 0°，但自然 reset 后初始 qpos 与原记录最大差约 0.0023 rad。
原 4 ms 对照也在第 65 步触发约 1.181° 越限，其初始 qpos 差约 0.0064 rad。
因此这是同种子/同动作重放，不是完整积分状态的精确回放，不能证明任意策略下稳健，
也不能把两者差值解读为只有时间常数不同的严格因果估计。
**本轮没有把 2 ms 候选写入默认模型；当前默认仍为 4 ms、腕部约束版本 1。**
应先解决长接触轨迹的数值限位问题，再从零运行相同预算的两组对比。
已有的失败运行与候选先验保留，不把部分 checkpoint 当作有效训练结果。

## 复查与产物

完整回归（含 CUDA）：`80 passed, 1 warning in 49.53s`；
告警是已有 Warp 数组转换溢出提示，未修复依赖。Ruff 通过。
新增测试检查碰撞导数、mimic、完整目标和零权重基线一致性。
这次回归使用默认 4 ms 腕部约束，不是 2 ms 候选的完整验收。
另行运行 `cli inspect`，69 个资产哈希通过，学生输入/动作仍为 160/17。

小型统计、上游校验及产物哈希保留在
[本轮审计](../references/retargeting_refinement_2026-10-22.json)。原始逐帧 JSON、数组、
日志、试验权重和故障状态保存在 `runs/`，不加入 Git。
关键复查入口（在仓库根目录，复用 `.venv`）：

```bash
.venv/bin/python scripts/diagnose_retargeting_failures.py --help
.venv/bin/python scripts/compare_retargeting_refinements.py \
  --output runs/refinement_review/objective_comparison.json
# 从新对照报告生成新目录的先验，不覆盖已冻结的试验文件。
.venv/bin/python scripts/check_refined_prior.py \
  --report runs/refinement_review/objective_comparison.json \
  --output runs/refinement_review/refined_prior_audit.json
.venv/bin/python scripts/run_prior_pilot.py --help
.venv/bin/python scripts/replay_wrist_failure.py --help
```

诊断依赖已保存的真实源帧选择、上轮手模型和对应审计数组；大型数据不随 Git 分发。
下一步是验证腕部数值约束、补足姿态数据覆盖，再进行等预算训练对比；
无需先手写一套能够抓起物体的闭合动作，也无需等待静态映射达到完美。
