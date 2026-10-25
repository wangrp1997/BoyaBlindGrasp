# CPU 抓取基线与 DexGraspBench 正对照

2026-10-24。按用户要求，后续主线转到可重复的抓取参考，不再持续以 Warp 静置诊断占据主线。
本次已建立独立 CPU 基线，UR16e＋Boya 固定12例有3例完成实际抬升至少10 cm、连续保持至少2 s。
尚无学习策略成功率或真机结果；默认训练后端和严格 reset 守卫未改。

## 已经确认的情况

之前包含不同问题：Warp 确有已复现的支撑接触差异；严格速度窗口失败又不等于明显漂移；
旧糖盒脚本还有抓住后继续下压的问题。不能将抓取失败统一归因于 Warp，也不能称剩余碰撞问题已解决。
详见[支撑诊断](remaining_reset_support_2026-10-24.md)和[掌心控制修正](palm_command_candidate_2026-10-23.md)。

本次先执行原生参考，再适配 Boya 的抓取位姿与分阶段控制。相同 Boya 物理模型在 CPU 上已有
可重复的抓取保持，说明可以沿抓取规划与执行继续推进。该结果不能证明 Warp 与 CPU 等价，
也不能证明原论文学习环境已通过验收。

## 上游参考真正运行了什么

参考 [DexGraspBench 官方仓库](https://github.com/JYChen18/DexGraspBench)，固定提交
`d9ea6cf282de1f463c20fa54b4f68d7025bad40e`；机器人网格固定 Menagerie 子模块提交
`9da3f77e7ef4cb588cefb3bae7209d20522062d8`。
原生执行使用隔离解包的 MuJoCo 3.3.2；未重装或替换本项目 MuJoCo 3.16.0。

| 正对照 | 样例选择 | 实测结果 | 判据 |
| --- | --- | --- | --- |
| 原生浮动 Shadow | 官方五对象，每对象 `scale010_pose000/0.npy` | 5/5 | 原六方向1 N，每方向2 s，原生采样位移<5 cm、转角<15° |
| 原生 UR10e＋Shadow 桌面抓取 | 同五对象，官方 `succ_collect` 文件各取索引0 | 5/5 | 原生预计算接近轨迹、pregrasp/grasp/squeeze/lift 后终点判据 |
| 桌面样例另加保持 | 上述相同执行终点，继续原指令与外力 | 5/5 | 另加2 s，每0.2 s检查原目标误差判据 |

五对象为 bottle、can、jar、piano、toy figure。桌面额外保持的最小实际升高分别为
96.707、97.908、97.425、97.759、95.264 mm。原生终点判据允许目标误差5 cm，
不能将这组结果写成全部实际抬升超过10 cm。

这些是官方已收集的成功姿态正对照，不是未经筛选的完整基准成功率。
本地执行原 `MjHO` 与评估类的仿真方法；省略 Hydra 批处理入口及解析指标。
浮动手初始接触预检采用直接读取原生 contact 的兼容写法，避免上游数组 body-id 的绑定错误；
没有修改原仿真动作和承力方法。两组原生测试均保持原协议的全局重力关闭，
桌面组对物体施加原生1 N向下外力；不能与 Boya 自重抓取直接比较成功率。

原生源代码、样例和资产均记录哈希。桌面样例来自固定数据集提交
`7f25e59b111ef3405aea242199ec3e07f2965c13`，只用 HTTP Range 提取五个文件并核对 CRC、大小、SHA-256，
没有完整下载10.773 GB的 UR10e 数据 ZIP，也没有计算该完整 ZIP 的哈希。

结果目录：

- `runs/dexgraspbench_native_grasp_20261024_v2/`
- `runs/dexgraspbench_native_tabletop_20261024/`
- [原生 UR10e＋Shadow 原速视频](../runs/dexgraspbench_native_tabletop_20261024/bottle_original_speed.mp4)

## Boya 适配与实际执行

入口为 `scripts/run_cpu_grasp_baseline.py --plan`，参数在 `configs/cpu_grasp_baseline.json`。
使用本项目全碰撞凸包的 YCB 对象、桌面、机器人模型、1 ms 物理步长、增益、限位、摩擦和惯量。
两腕仍活动，掌心仍由原8轴 `command_margin` 控制及指令积分驱动，手指仍经过原限速指令。
物体受原模型重力，不施加物体外力、不焊接物体；运行中不剪状态、不重置物体位姿或速度。

分阶段为：固定1 s预热→接近上方→等待接近误差收敛→下降→等待→固定掌心目标闭合→
收紧→竖直抬升指令15 cm→保持3 s。每次到位等待最多4 s，要求位置误差≤1 mm连续0.1 s；
超时会记录 `arrived=false` 并继续作为失败诊断，不以到位标记代替物理成功判据。

局部几何规划器 `scripts/plan_cpu_baseline_grasp.py` 使用物体几何和独立 `MjData`，
拟合物体相对掌心平移与16个手指角度，约束指尖距离、接触面朝向、桌面间隙和自碰撞。
它是本地最小二乘拟合，不是 [BODex 原始优化器](https://github.com/JYChen18/BODex)，
没有力封闭保证，也不是盲抓策略。初始具名关节模板来自只读 CanonDex 的
`assets/gestures/boya/adaptations/five_finger_wrap.json`，该模板是仿真初始姿态，
并非已验收成功抓取；只使用手指角度，未移入其他项目的腕锁定或动力学设置。

规划中已补上非排除手部自碰撞约束；早期遗漏会产生约6.3 mm的拇指/食指交叉。
独立测试先用 MuJoCo 实际接触确认已知坏姿态穿透>4 mm，再检查规划结果<1 mm，
并确认规划没有修改在线环境的 qpos/qvel/ctrl。规划优化有250次预算；
杯子1.0达到预算而未报告数值收敛，仍如实记录，动态抓取是否成功单独验收。

本基线使用独立固定预热流程，另外记录本项目原连续速度窗口，不改训练守卫；
本次12例在预热阶段均达到原速度窗口。结果未用于启动原4096-world训练。

## 固定12例结果

四对象、三尺度，名义复位、无随机扰动，每例执行一次，全部保留。
动态成功要求在 lift/hold 阶段同时满足：实际升高≥100 mm、物体不接触桌面、存在手/物接触、
物体在抬升目标10 cm内，并连续至少2 s。位置和接触条件每物理子步检查。
该工程判据不是原论文完整30 s评估。

| 对象 | 尺度 | 最高实际升高 mm | 最长有效保持 s | 成功 |
| --- | --- | ---: | ---: | --- |
| 糖盒 | 0.8 | 140.498 | 3.566 | 是 |
| 糖盒 | 1.0 | 1.096 | 0 | 否 |
| 糖盒 | 1.2 | 99.291 | 0 | 否 |
| 芥末瓶 | 0.8 | 1.049 | 0 | 否 |
| 芥末瓶 | 1.0 | 3.345 | 0 | 否 |
| 芥末瓶 | 1.2 | 13.786 | 0 | 否 |
| 苹果 | 0.8 | 5.584 | 0 | 否 |
| 苹果 | 1.0 | 138.315 | 1.258 | 否 |
| 苹果 | 1.2 | 6.646 | 0 | 否 |
| 杯子 | 0.8 | 6.348 | 0 | 否 |
| 杯子 | 1.0 | 140.701 | 3.559 | 是 |
| 杯子 | 1.2 | 132.113 | 3.446 | 是 |

3/12是这组固定工程案例的结果，不能外推79对象、随机初始状态或学习策略成功率。
糖盒1.2没有达到100 mm；苹果1.0没有保持2 s，均未计成功。
全12例逐子步腕角越限最大0°。三个成功案例另有：

| 对象/尺度 | 实际腕速峰值 rad/s | mimic误差峰值 rad | 10 ms采样最深手/物接触 mm |
| --- | ---: | ---: | ---: |
| 糖盒0.8 | 0.4211 | 0.01988 | −2.0814 |
| 杯子1.0 | 0.2162 | 0.01375 | −0.8437 |
| 杯子1.2 | 0.5397 | 0.01351 | −0.9213 |

三个成功案例记录的手/桌接触均为0；腕角/速度/mimic按1 ms统计，接触深度表按10 ms轨迹采样，
不能称为逐子步最深穿透。仍需完善失败位姿、闭合保持与耦合质量，不能据此宣称硬件响应已标定。

完整记录在 `runs/cpu_stage_baseline_four_objects_20261024/`，包含配置、逐例计划、报告、轨迹。
当时脚本快照 `script_at_run.py` 保留；最终源码删除未启用的反馈实验分支，仅保留几何分阶段基线。
最终源码对杯子1.0独立重跑，最高升高、保持时长、腕速和mimic指标与原运行一致：

- `runs/cpu_stage_baseline_mug_replay_20261024/`
- [Boya 杯子抓取原速视频](../runs/cpu_stage_baseline_mug_replay_20261024/boya_mug_original_speed.mp4)

视频使用保存的真实关节轨迹重放、25 fps，无帧插值；不是重新积分的第二次动力学实验。
独立重复指的是生成该视频之前重新执行了完整 CPU 动力学流程。

## 复跑与验证

直接复用现有 `.venv`。几何拟合额外使用已有 SciPy 1.18.1，项目提供 `baseline` 可选依赖声明；
本轮没有安装/更新共享依赖。原生参考的3.3.2与 trimesh/transforms3d只在下载目录隔离解包。

```bash
.venv/bin/python scripts/run_cpu_grasp_baseline.py \
  --data-root /mnt/public/datasets/BoyaBlindGrasp --plan \
  --output runs/NEW_cpu_baseline

.venv/bin/python scripts/run_cpu_grasp_baseline.py \
  --data-root /mnt/public/datasets/BoyaBlindGrasp --plan \
  --objects 025_mug --scales 1 --save-model \
  --output runs/NEW_cpu_mug

PYTHONPATH="$PWD/downloads/dexgraspbench_rest_20261024/mujoco332:$PWD/downloads/dexgraspbench_rest_20261024/vendor" \
  .venv/bin/python scripts/run_dexgraspbench_reference.py --output runs/NEW_native_fc
PYTHONPATH="$PWD/downloads/dexgraspbench_rest_20261024/mujoco332:$PWD/downloads/dexgraspbench_rest_20261024/vendor" \
  .venv/bin/python scripts/run_dexgraspbench_tabletop_reference.py --output runs/NEW_native_tabletop
```

输出目录必须不存在。新克隆不含数据、下载源代码、原生样例、二进制模型或视频；
上述原生命令依赖本机已审计的下载目录。文件哈希与下载范围详见
`references/cpu_grasp_baseline_2026-10-24.json`。

本轮先运行既有CPU回归105 passed/30 skipped，再加入规划物理回归1 passed。
最终含新增测试的CPU全套106 passed/30 skipped（15.80 s），Ruff及git diff检查通过；
没有重跑 GPU 回归，因为本轮新增路径仅为独立CPU脚本，28个生产源码/默认配置哈希与此前轨迹审计一致。

## 后续工作边界

优先围绕固定12例的抓取位姿、可执行接近路径及闭合保持提高基线覆盖，再用相同已记录动作
与状态做 GPU 对照。继续保留全部失败，不能只留杯子视频或以3次成功代表普适抓取。
这条工程对照为学习诊断提供参考，不将脚本抓取成功设为开始学习的新硬门槛。
原论文重建/PPO/DAgger目标保持，但本轮未启动训练；不把这个独立脚本直接当论文教师。
Warp的47个无广义约束力状态及三清洁剂瓶分叉问题保留为独立支线，不为推进而放宽原训练守卫。
