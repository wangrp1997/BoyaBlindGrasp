# 接触与从动问题的修复依据及固定样本验证

**后续已接入双侧真实表面生产判定并完成CPU/GPU验收。**
见 [实现与实际短训练](dual_surface_coverage_fix_2026-10-25.md)。下方“未部署”描述本次定位阶段；
碰撞分解及mimic载荷响应仍未修复。

2026-10-25。回应“如何解决，原论文或参考项目有没有方案”。本轮完成原始资料检索、
一个候选的全批否定结果，以及深接触完整快照上的双侧表面检查；**没有修改生产物理或奖励**。

## 原文与参考分别能提供什么

| 来源 | 已确认的做法 | 可用于本项目的范围 |
| --- | --- | --- |
| [目标论文 III-D / Table I](https://arxiv.org/html/2609.31323v1) | 限速指令积分、PD与重力补偿；奖励为内表面覆盖、抬高、保持 | 保留方法。没有明确穿透惩罚，未给Boya的mimic/接触参数 |
| [作者项目页](https://blindgraspreflex.github.io/) | 本次访问仍为Code Coming Soon | 不能声称拿到了作者防穿透实现 |
| [DexGraspBench固定提交源码](https://github.com/JYChen18/DexGraspBench/blob/d9ea6cf282de1f463c20fa54b4f68d7025bad40e/src/util/hand_util.py) | `_add_object`把每个convex_piece分别建碰撞geom；手部有明确solimp/solref | 优先借分块碰撞建模。它是抓取评估器，不是目标论文的RL训练环境 |
| [GraspXL Eq.6](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03801.pdf) | 好/坏区域接触区分、按物重封顶的力奖励、手/物速度正则 | 提供额外奖励约束的参考；直接加入会改变目标方法，应单列消融 |
| [NVIDIA稳定性指南](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.2/dev_guide/guides/articulation_stability_guide.html) | 指出接触、强驱动、mimic竞争；按有效惯量、力矩、自然频率、阻尼与步长配套建模 | 说明从动误差需做载荷响应适配；PhysX参数不能直接当MuJoCo或Boya实测值 |

目标论文使用另一只手，没有给这四对Boya从动关节的参数。其三项奖励中没有深度截断，
所以“存在深接触得分”不能单独证明我们写错了原奖励公式，也不能证明策略已学会钻漏洞。
要先区分真实表面接触、碰撞近似形成的接触，以及实际动力学重叠。

## 中点候选：有几何依据，但不能修复当前深接触

[MuJoCo mjContact定义](https://mujoco.readthedocs.io/en/stable/APIreference/APItypes.html#mjcontact)
明确规定pos是两侧几何之间的中点，dist为有符号间距，法向从geom0指向geom1。
因此手侧表面点可由 `p_hand = pos - dist * n_hand / 2` 恢复。
用MuJoCo实际双球碰撞，在1、10、25 mm重叠下检查两侧点到球心的半径，误差均为0。
这是几何推导与数值验证，不是原论文公开的实现。

先在四个已录世界的480个计奖姿态上重算GPU forward：原接受标志与保存日志完全相同，
中点与手侧表面点的覆盖均为26次，没有减少深接触。该局部结果不包含原全批最深的世界。

随后用原恢复配置在GPU0新跑4096世界、3次PPO更新、393216交互，仅为诊断采样：
96策略步/8.064 s，未完成回合，不能计算抓取成功率。生产仍用原奖励；候选在同一批原GPU
接触上旁路计算，逐边界接受标志继续与原inner核对。结果为：

| 旁路判断 | 原中点 | 手侧表面点 |
| --- | ---: | ---: |
| 得分部位次数（世界×边界×连杆） | 7709 | 8010 |
| >5 mm的有效接触部位次数 | 11 | 131 |
| >10 mm的有效接触部位次数 | 3 | 4 |
| 最深被接受接触 | 18.806 mm | 18.806 mm |

原>5 mm的11项没有任何一项被候选消除。它不是解决深接触的有效单项修复，**未采用**。
不能因中点的定义有依据，就提前把换坐标点宣布成解决方案。

## 完整快照定位到对象侧的碰撞近似

保存上述运行中最深得分时刻的完整 `TaskSnapshot`，包括Warp数据、任务张量、模型字段及
任务RNG；它仍不是包含PPO网络/优化器的训练恢复快照。

world3942，`065-j_cups` 1.0尺度，4.452 s，拇指末节thdistal有效接触约18.806 mm，
原覆盖为1、覆盖奖励0.084。用同一qpos和每世界模型字段在CPU只重算几何，
物体geom缓存已显式刷新：所有手/物接触的最大重叠GPU18.906971 mm、CPU18.906874 mm，
差约0.000097 mm；body位置最大差1.46e-7 m。因此**此例**不是Warp独有的碰撞深度误报。

对原GPU接触恢复双方表面点，并查原始CAD三角形距离：

| thdistal上原被接受的接触 | 手侧表面点距手CAD | 对象侧表面点距杯CAD |
| --- | ---: | ---: |
| 18.806 mm | 0.0348 mm | 3.588 mm |
| 18.790 mm | 0.0281 mm | 4.852 mm |
| 18.790 mm | 0.0010 mm | 4.797 mm |

手侧确实接近原CAD，但对象侧碰撞点不在真实杯面附近。当前对象库每个网格使用单个
凸包碰撞；`all_convex_hulls_v1`意味着全部可切换网格均有已编译凸包，**不表示每个对象
已经做了凸分解**。凹形区域被凸包近似，这是可确认的模型差别。

现有覆盖只检查手侧CAD，没有检查对象侧原网格。以同一已有2 mm CAD距离容差检查双方
表面点，该固定样本的覆盖从1变成0，无需新增“穿透超过N mm就扣分”的阈值。
这是一个样本上的几何候选结果，**未部署到生产reward，未完成全对象验证**。
这些距离是无符号距离，不应直接当作真实CAD的有符号穿透深度。

## 具体修复顺序

1. **碰撞几何适配。** 先用该杯子的完整快照检验多凸分块碰撞，保留视觉网格、源坐标、
   质量和惯量。确认凹面没有被额外填平，再扩展对象库与必要的手部碰撞近似。
   这借鉴DexGraspBench的实际做法；碰撞形状改变后需重新验证落稳、接触容量及CPU/GPU一致性。
2. **覆盖真实性。** CPU/Warp一致地检查双方真实表面与正确法向，保留掌侧覆盖的语义。
   上述固定样本支持补对象侧检查，但尚不构成全部深接触已消除的结论；
   采用时应记录覆盖模式并阻止旧checkpoint静默混用。
3. **Boya载荷响应。** 从同一完整状态区分驱动、接触与四对mimic的约束响应，核对驱动
   力矩、有效惯量和阻尼。URDF中的10 N·m不是已测电机力矩；参考手参数也不是Boya标定。
   这部分尚未得到修复，不能靠修改覆盖奖励修好，不能把强行写回从动角度当成物理解。

GraspXL的额外力/速度正则可在有标签的比较分支验证。目标论文未包含的惩罚不应以
“原论文修复”名义加入主线。此次没有继续扫描此前停止的接触时间常数、惯量或腕部增益。

## 复跑与验证

`scripts/probe_contact_surface_points.py`可检查已录世界；
`scripts/capture_surface_failure.py`在原计奖旁增加候选并保留最大异常完整快照；
`scripts/inspect_surface_snapshot.py`检查快照上的原GPU点、CPU凸包及双方CAD。

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 .venv/bin/python scripts/capture_surface_failure.py \
  --config configs/verified_support.toml --data-root /mnt/public/datasets/BoyaBlindGrasp \
  --prior runs/prior_coverage_20261023/position_rank6.npz \
  --worlds 4096 --iterations 3 --max-hours 0.15 --seed 0 --record-policy-steps 96 \
  --output runs/FRESH_SURFACE_CANDIDATE
.venv/bin/python scripts/inspect_surface_snapshot.py --capture runs/FRESH_SURFACE_CANDIDATE
```

本次运行 `runs/surface_candidate_gpu0_20261025_202721/`，PID2256890已结束。
完整快照、记录数组和权重均忽略；摘要/来源/哈希见同名references JSON。
原资料原文下载中，MuJoCo网页403、NVIDIA超时、GitHub直连中断均保留；这些页面通过
web检索工具核实，GitHub固定提交源码同时使用此前已校验的缓存。
Ruff通过，实际GPU同接触旁路与CPU固定几何检查完成；生产任务/控制/碰撞源码未改。
