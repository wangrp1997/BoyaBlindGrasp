# 双侧真实表面覆盖判定：实现与验收

2026-10-25。已将此前固定样本的双侧表面检查接入生产CPU/Warp任务。
本次修复覆盖误判，碰撞分解和mimic载荷响应仍待修复。

## 实际行为

`configs/verified_support.toml`选择 `task.coverage_contact_mode="dual_surface_witness_v1"`。
对对象接触，从MuJoCo中点恢复手侧与对象侧各自的表面点，再分别检查原CAD距离和法向；
手侧还必须符合掌侧方向。双方均通过才产生该连杆的覆盖奖励。
距离容差仍为已有2 mm、法向阈值仍为已有0.5，没有新加穿透深度截断。

对象侧使用当前世界选中的原网格和geom变换，不用凸包面替代真实CAD。
GPU为原始对象三角网格建立查询树，按每世界当前 `geom_dataid` 选择；切换对象/尺度后
立即跟随新网格。CPU缓存同样按mesh ID区分，保留各自的局部坐标变换。

教师any-contact输入、学生160维历史与17维动作保持原接口。
覆盖分项的接受规则改变，高度、保持、成功判据与其原权重继续采用原实现。
物理质量、惯量、碰撞形状、接触/关节参数和控制器均未修改。
真实表面之间的深接触仍可产生覆盖奖励；它需要由后续物理建模改善，不能靠本项过滤解决。

原论文没有公开内表面掩码的完整实现；本模式是有来源和验证的重建适配，
不是作者原始实现。恢复配置的未公开项清单已补充接触定义。

## 历史兼容

缺少新字段时保持 `hand_midpoint_v1`，旧 `configs/reproduction.toml`及其metadata/fingerprint
保持原意义。新模式进入资产metadata和fingerprint；checkpoint加载显式检查覆盖模式，
即使允许不同对象资产也拒绝跨模式静默加载。已验证缺字段旧checkpoint能按旧模式读回。
已有先验与机器人接口仍可使用，新规则教师需从与其模式一致的配置开始。

## 固定异常样本的生产代码验证

从 `runs/surface_candidate_gpu0_20261025_202721/surface_peak_snapshot.npz`恢复原4096世界、
237变体的完整任务状态；旧接受标志与保存记录逐项完全一致。
在**同一份原GPU接触缓冲区**上调用新生产判定，没有重算碰撞或步进动力学：

| 检查 | 旧规则 | 双侧真实表面 |
| --- | ---: | ---: |
| 全批被接受的连杆数 | 127 | 103 |
| world3942杯子覆盖（GPU） | 1 | 0 |
| 同一原接触的CPU覆盖 | 1 | 0 |

全批27个原接受项被排除，另3项因手侧表面点恢复而被接受；不能将其全部直接标成
已人工验证的真/假接触。教师any-contact标志完全相同，qpos/qvel/ctrl与任务RNG逐项未变。
杯子原覆盖奖励0.084对应项被消除；其高度奖励不由这项过滤清零。

本例原得分接触的对象侧点离真实杯面3.588–4.852 mm，详见
[定位依据](contact_repair_basis_2026-10-25.md)。完整判定结果保存于
`runs/dual_surface_snapshot_verification_20261025_v1/report.json`及 `flags.npz`。

## 回归验证

完整CPU/CUDA support_v1回归：**167 passed，10条已有Warp转换RuntimeWarning，142.04 s**。
Ruff与diff格式检查通过。新增测试覆盖：

- 双方真实表面上的接触，以及双方CAD点均有效的12 mm接触仍按规则保留。
- 对象侧离面、对象法向不符、手背、桌面、正间距接触被拒绝。
- 两种尺度、两个世界与两种geom顺序的CPU/GPU一致性。
- 新模式改变身份但不改变物理资产数组；旧模式缺字段兼容与checkpoint跨模式拒载。
- 两种模式的奖励分项核对、回合尾计奖时长、只读记录不改任务与RNG。

```bash
CUDA_VISIBLE_DEVICES=0 BOYA_TEST_CUDA=1 BOYA_TEST_COLLISION_KERNEL=support_v1 \
  OMP_NUM_THREADS=2 .venv/bin/python -m pytest -q
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 .venv/bin/python scripts/verify_dual_surface_snapshot.py \
  --capture runs/surface_candidate_gpu0_20261025_202721 \
  --output runs/FRESH_DUAL_SURFACE_VERIFICATION
```

## 实际学习链路

GPU0新模式从头完成4次PPO更新、524288交互、4096完整回合，237变体均有回合，成功0。
运行 `runs/dual_surface_ppo_gpu0_20261025_212718/`，PID2357959已结束。
启动前GPU0已有2829 MiB/93%共享负载；本次墙钟283.52 s包含编译、reset与记录，
不能作为独占GPU稳态吞吐。本次没有启动长预算训练。

全部524288个世界×计奖时点的诊断接受标志与新生产inner完全相同，
奖励分项重加最大误差5.96e-8，说明新模式实际走通采样、PPO更新、保存和回合重置。
逐子步腕角越限0°，腕速峰值22.12311 rad/s、mimic峰值0.388676 rad，尚未修好载荷响应。

本条新学习轨迹仍有6097个正覆盖样本，被接受接触最大13.826 mm；
>5 mm有效接触发生于70世界、109个计奖时点，仅靠此类接触产生的覆盖占总覆盖1.442%。
它们通过了双侧真实表面判定，**不能称深接触计分已全面排除**。
本次与旧模式不是同一动作轨迹，不能直接拿其比例变化断言改进或恶化；
同一原接触的确定结论是前述杯子覆盖1→0。

摘要、源码快照、原GPU奖励分项与新检查点保留在运行目录；审计与哈希见同名references JSON。
后续仍应修碰撞分解与mimic/驱动载荷响应，取得有效教师后再训练学生。
