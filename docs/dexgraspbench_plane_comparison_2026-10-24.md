# DexGraspBench有桌面支撑；移除支撑与平面对照

2026-10-24。用户先提出取消桌面，再确认记忆中DexGraspBench的物体放在桌面上。
核对结果：用户记忆正确，桌面抓取确有支撑碰撞；不能把关闭全局重力解释成物体悬浮。

## 官方代码的实际含义

固定提交 `d9ea6cf282de1f463c20fa54b4f68d7025bad40e`：

- [`MjHO._add_object`](https://github.com/JYChen18/DexGraspBench/blob/d9ea6cf282de1f463c20fa54b4f68d7025bad40e/src/util/hand_util.py#L131)
  在 `has_floor_z0=True` 时创建z=0的 `mjGEOM_PLANE`，物体有自由关节，碰撞为多凸块。
- 同一模型构造器关闭全局重力；
  [`tabletopArmEval`](https://github.com/JYChen18/DexGraspBench/blob/d9ea6cf282de1f463c20fa54b4f68d7025bad40e/src/task/eval_func/tabletop_arm.py#L11)
  在接近开始前对物体施加向下 `10 * obj_mass` 的力。名义0.1 kg对应1 N，
  因此物体同样由支撑面承重，不是完全不受力。
- 它使用给定的物体姿态/抓取轨迹，CPU设置 `noslip_iterations=2`、`impratio=10`。
  本机Warp未实现noslip。不能只换平面就声称复制了完整原生协议。

之前的[原生桌面抓取正对照](cpu_grasp_baseline_2026-10-24.md)确实开启了该平面，
五例通过原生终点及额外保持；此前[原生静置38姿态](dexgraspbench_rest_2026-10-24.md)
也使用向下承重，不能与无重力/无外力/无地面的另一组空中对照混淆。

## 本次试验

扩展独立诊断 `scripts/compare_recorded_support_thickness.py`，新增
`--support plane|none` 和 `--seconds`，默认仍是此前box厚度对照。
生产环境、桌面、重力、初始分布及静止守卫均未改。

取原记录中的清洁剂瓶world863/358/3199、糖盒595及积木3177，
保留对象初态、质量/惯量、碰撞网格、摩擦、接触参数和1 ms步长。
各自构建独立物体场景；Warp显式选`support_v1`。结果不代表4096-world完整验收。

### 无支撑，重力保持开启

CPU和Warp各5例，自由积分0.1 s。所有样本接触数为0，下降约49.5405 mm。
按离散积分解析式 `vz0*N*dt + gz*dt²*N*(N+1)/2` 检查：
CPU最大误差约1.32e-16 m，Warp约7.93e-8 m，全部通过。
这组实验没有施加物体轨迹或外力，也没有在运行中清零速度。
移除支撑后物体会下落，不能把它当作解决桌面静置的方法。

### 同高度plane代替厚箱体

将支撑面设为z=0.6 m的plane，保留原接触参数与正常重力，运行5 s。
下表是最后1 s的最大位移mm；厚箱体列引用前一轮对应独立场景的记录：

| 原world/对象 | CPU厚箱体 | CPU平面 | Warp厚箱体 | Warp平面 |
| --- | ---: | ---: | ---: | ---: |
| 863 清洁剂瓶1.2 | 0.000776 | 7.430195 | 5.845298 | 7.395742 |
| 358 清洁剂瓶1.2 | 0.000776 | 7.747473 | 8.464172 | 0 |
| 3199 清洁剂瓶1.2 | 0.000776 | 4.135939 | 4.303353 | 3.443240 |
| 595 糖盒1.0 | 2.531819 | 2.213830 | 2.695516 | 2.152830 |
| 3177 积木G0.8 | 0.000030 | <0.000001 | 0.098789 | 0.167119 |

CPU仅积木达到原速度窗口，Warp仅world358达到；所有平面实验最后1 s都有接触记录。
平面并未普遍改善静置，CPU也出现毫米级运动。因此不能把这组平面下的剩余运动全部称为
Warp独有故障，也不能把前一轮厚度敏感性推广成“原桌面是唯一根因”。

这些结果进一步要求区分初始支撑姿态、扫描网格/碰撞表示、接触构造及求解差异。
本轮没有移入DexGraspBench的质量、摩擦、noslip或预设姿态，也没有放宽静止守卫。
原全量静止问题仍未解决，保留所有失败。

## 复跑与审计

```bash
.venv/bin/python scripts/compare_recorded_support_thickness.py \
  --data-root /mnt/public/datasets/BoyaBlindGrasp --backend cpu --support none \
  --seconds 0.1 --output runs/NEW_no_support_cpu
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/compare_recorded_support_thickness.py \
  --data-root /mnt/public/datasets/BoyaBlindGrasp --backend warp --support plane \
  --collision-kernel support_v1 --output runs/NEW_plane_warp
```

正式记录在 `runs/recorded_{no,plane}_support_{cpu,warp}_20261024/`，
精确目录名和哈希见 `references/dexgraspbench_plane_comparison_2026-10-24.json`。
20个独立动力学对照完成；无支撑分支额外通过自由落体断言。
模型导出精度/独立场景的边界与[上一轮支撑厚度试验](tabletop_environment_review_2026-10-24.md)相同。
没有后台训练，28个生产源码/默认配置哈希不变；Ruff及diff检查通过。
