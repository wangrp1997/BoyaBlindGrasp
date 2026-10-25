# 可参考项目与木块接触生成对照

2026-10-26。**有可参考的实现，也已有一个在 CPU/Warp 均有效的静态修复候选；
尚未完成全对象的动态验收。** 本轮没有修改生产物理、训练配置或原始数据。

## 优先参考的现成实现

- **DexGraspBench**：固定提交 `d9ea6cf282de1f463c20fa54b4f68d7025bad40e`。
  `src/util/hand_util.py:142` 从 `urdf/meshes` 加载独立凸块，构建物体碰撞；
  同文件 107–111 行明确配置接触 solimp/solref 并说明改善小穿透下的支持力。
  本机已有该项目源码、机器人资产和预选抓取样本的运行记录，是同 MuJoCo 的首要参考。
  它的 Shadow 手与 Boya 不同，参数不是 Boya 硬件标定；不能抄参数即宣称适配完成。
- **ManiSkill**：固定提交 `62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3`。
  `mani_skill/utils/building/actors/ycb.py:33` 独立加载 `collision.ply` 的多凸块碰撞，
  同时加载 `textured.obj` 作为视觉模型。该源码支持视觉与碰撞分离的工程方法，
  不支持“其所有物体都绝对静止或无穿透”的结论。

本轮尝试在线重新读取三份官方源文件，连接均被重置，失败原样记录。
以上具体代码结论来自本机先前保存的固定提交主源文件，并重新计算了 SHA-256；
不是声称已读取远端最新版本。来源、哈希和网络记录在同名 references 审计中。

## 本轮真正排查了什么

上一候选 `runs/discrete_convex_ppo_gpu0_20261025_v3/` 的木块
`070-a_colored_wood_blocks` 1.0 / world3143 / boundary31 记录约32.648 mm手物深接触。
本轮只运行首个32步、4096世界、1次PPO更新，共131072 transitions，没有完整回合，
在相同世界/对象/时点再次出现约34.079 mm异常。两次GPU运行不是逐位确定重放。
新完整快照在 `runs/contact_boundary_cpu_warp_20261026_v1/`。
这不是新的抓取成功率、完整回合或长预算训练结果。

冻结该快照后，原生 CPU 重算与原 Warp 接触一致：
body位置最大差6.73e-8 m、geom位置最大差7.98e-8 m、geom旋转矩阵最大差3.23e-7。
关键碰撞对为 `boya_collision_7`（拇指末节）和 `object_piece_16`。

| 同一姿态、原网格、零积分 | CPU接触深度 | Warp接触深度 |
| --- | ---: | ---: |
| 当前多点接触路径 | 34.07936 / 33.93281 mm | 34.07941 / 33.93288 mm |
| 诊断中关闭MULTICCD | 0.140217 mm | 0.140186 mm |

这是**接触生成路径的受控对照**：没有修改质量、惯量、关节增益、力矩上限、摩擦、
姿态、初速度或原数据，也没有积分或通过裁剪qpos/qvel消掉异常。
单独编译同一原物体/尺度仍能重现34 mm；只改代理网格的惯量编译模式为legacy也无效。
因此不能把结果解释成“每个物体单独编译就能修好”。

进一步从同一姿态提取两个碰撞网格，重编译为最小案例后，默认多点接触变为约0.146/0.140 mm。
重编译前后两组世界顶点的双向最近距离最大误差为5.75e-10 / 8.44e-10 m。
几何点集基本一致，接触生成却有明显变化，后续应检查网格预处理、凸面特征及多点流形生成。
这个检查没有证明所有场景的单对距离查询都是真值，也没有完成原CAD有符号穿透体积验证。

**当前可以确认：该例的厘米级记录与多点接触路径有关，不足以直接断言原始CAD穿透了34 mm。
单接触方案只在此冻结状态通过，尚不能说全对象物理穿透已解决。**
其他碰撞对仍有毫米级接触深度；单点接触数量也减少，桌面支撑与带载抓持必须另验。

## 接下来的具体修复路线

1. 保留这个完整状态和最小案例，核对原网格凸面特征、法向与多点接触生成。
   将原生CPU、现Warp和单接触候选作为同状态对照，继续区分真实重叠和生成异常。
2. 验证稳定的接触生成修复或回退方案。MULTICCD关闭只用于隔离诊断，未写入默认；
   不因这一例静态有效就全场关闭，也不重新扫描此前停止的腕增益、惯量或接触时间常数。
3. 候选需覆盖全部237变体/4096世界、原静置窗口和真实带载轨迹，检查接触/约束容量、
   原CAD接触、支持力、mimic和腕角。物理模型修复不能由奖励过滤代替。

不剔除对象、不改写实际速度、不修改原任务奖励来掩盖物理问题；保留目前已验证的从动修复。
暂时没有证据要求更换整个引擎。DexGraspBench用于同引擎资产与接触实现对照，
ManiSkill用于YCB碰撞资产流程对照，任何后端迁移都不能替代这套同状态核对。

## 复查入口

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 .venv/bin/python scripts/capture_contact_boundary.py \
  --capture-boundary 31 --config configs/convex_mimic_candidate.toml \
  --data-root /mnt/public/datasets/BoyaBlindGrasp \
  --prior runs/prior_coverage_20261023/position_rank6.npz \
  --output runs/NEW_CONTACT_CAPTURE --worlds 4096 --iterations 1 --max-hours 0.15 \
  --seed 0 --device cuda:0 --record-policy-steps 32 --audit-reward-contacts
.venv/bin/python scripts/inspect_surface_snapshot.py \
  --capture runs/NEW_CONTACT_CAPTURE --save-pair-case
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/probe_captured_object_collision.py \
  --capture runs/NEW_CONTACT_CAPTURE --cuda
.venv/bin/python scripts/probe_pair_collision.py --capture runs/NEW_CONTACT_CAPTURE
```

Ruff通过；新旧真实快照几何检查及CPU/CUDA静态对照已执行。
旧杯子仍为GPU约18.90697 mm / CPU约18.90687 mm，未改变其几何结论。
本轮仅改诊断脚本与文档，未重复生产单元全量测试；此前181＋1通过结论保留。
运行数组、网格最小案例、权重和快照继续忽略，新克隆不自带这些本地产物。
