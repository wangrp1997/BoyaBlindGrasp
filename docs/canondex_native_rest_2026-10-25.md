# CanonDex 原生物体是否会动：2026-10-25 实测

会。原生数据里的手机默认桌面姿态在本机 CPU PhysX 中先倒下，再落稳；
瓶子、罐子的一些源姿态也有初始调整。落稳之后，已测 20 个姿态最后 1 秒的位置变化均小于
0.005 mm。不能将“没有通过速度窗口”直接等同于物体明显滑走，也不能假定所有原生物体加载后立刻不动。

这次测的是 CanonDex 自己配置的 DGN 瓶子、罐子、手机，不是上一轮导入的 YCB。
仅覆盖三个模型及其全部 20 个源桌面姿态，不代表 DGN_5k 全库。

## 使用的资产与流程

- 原配置：CanonDex `assets/objects/dgn/dgn_bottle.json`、`dgn_can.json`、`dgn_phone.json`。
  原配置尺度均为 0.06、质量 0.1 kg、摩擦 0.6，默认姿态索引分别为 1、0、2。
- 数据：`/mnt/hdd/tro_grasp/baselines/Dexonomy/assets/object/DGN_5k/processed_data/`。
  旧配置的数据目录在本机缺失，仅在本项目独立 JSON 中绑定现有目录。
  原生 `load_object` 的官方 subset lock 文件大小／SHA 校验仍执行；不改变网格、尺度、惯量来源或姿态。
- 使用原生 `ObjectAsset`、`spawn_object`、`GraspPhysicsConfig()`、`create_scene` 和
  `preserve_hand_collision`；完整 UR16e＋Boya 场景有 29 个刚体，保留原生地面。
  机械臂／手资产复用上一轮只读路径适配器，说明见
  [上一轮资产适配与同物体测试](canondex_object_support_2026-10-25.md)。
- 原生 CoACD 多凸块及默认 PhysX 烹饪方式保持不变，未使用上一轮 YCB 的四面体诊断表示。
  原生姿态使用数据集旋转，并按 CanonDex 原加载器将实际碰撞最低点平移到 z=0。
- CPU 三批完整测量：8＋9＋3 个姿态，每个 12 s、dt=4 ms、逐步记录。
  默认休眠参数未改（USD sleepThreshold 约 5e-5，为能量阈值）。
- 场景全局重力为 0；原生加载器给每个动态物体施加向下 1 N，相当于 10 m/s² 重力。
  无机器人接触不等于物体不受力。每个姿态只在开始写入一次位姿及零速度，观测期间不改写状态。
- 六个实际启动到物理测量的场景均保存了同一动态物体的 0.1 s 自由落体校准：
  实测加速度约 9.999991 m/s²，最大竖直速度误差小于 1e-6 m/s。

## CPU 完整结果

“全程最大位置变化”相对各姿态初始物体根位置；“最后 1 s”相对第 11 s 物体根位置。
两列的最大值可能来自不同姿态。它们描述实际轨迹，不是稳定阈值的替换。

| 原生模型 | 源姿态数 | 全程最大位置变化 | 最后 1 s 最大位置变化 | 最后 1 s 最大转角 |
| --- | ---: | ---: | ---: | ---: |
| 瓶子 | 8 | 3.809995 mm | 0.004948 mm | 0.013798° |
| 罐子 | 9 | 2.047776 mm | 0.001818 mm | 0.003496° |
| 手机 | 3 | 66.164448 mm | 0.000060 mm | 0.000297° |

三个默认配置姿态的区别更直接：

- 瓶子默认姿态 1：全程位置变化约 0.069829 mm，最后 1 s 约 0.000563 mm。
  最后 4 s 的位姿窗口通过，但角速约 0.0696 rad/s，原生 0.05 rad/s 门槛未过。
- 罐子默认姿态 0：全程约 0.047523 mm，最后 1 s 约 0.000127 mm；原生位姿／速度窗口通过。
- 手机默认姿态 2：首秒内位置变化约 66.164448 mm、转角约 89.866973°，随后稳定；
  最后 1 s 约 0.000037 mm，原生位姿／速度窗口通过。
  这个案例的“最终通过”不能被解释为“初始姿态没有动过”。

全 20 项最后 1 s 每步均有地面接触，机器人接触记录均为 0。
末段使用 CanonDex 原 `assess_stability`：位姿窗口 20/20；位姿＋速度窗口 18/20。
在保存轨迹上按原入口每十步、最早 6 s、最晚 12 s 的检查方式离线复核，
同样只有 18 个姿态能通过其连续窗口；未通过的是瓶子姿态 1、手机姿态 0。

另外，仅比较 BoyaBlindGrasp 的速度条件（≤0.002 m/s、≤0.02 rad/s、连续 0.2 s），
前 5 s 有 14/20 项满足，整条 12 s 轨迹也为 14/20。
这不是本项目完整 reset 守卫的成功率：桌面／物体分布／物理后端不同，且此处只比较速度窗口。
这 6 项不满足速度条件，仍不能据此说它们都在明显滑动。

## 原仓库已有记录也能交叉核对

CanonDex 自己归档的
`docs/dev/grasp/batch_evidence/dgn_tabletop_v1_native_resume_01/jobs/preparation/`
下三条 placement 记录显示：

- CPU 瓶子原生静置失败：最后 4 s 位置变化约 0.005991 mm，角速约 0.1540 rad/s。
- 罐子通过。
- 手机通过，但其初始到最终位置已变化约 66.366291 mm、转角约 90.081887°。

手机在旧记录中向另一侧倒下，细微扰动／实现版本不同，不能称逐位重放；
两份证据都显示原生手机先倒下再通过静置准备。旧记录与本轮的源码／版本不混为同一次测试。

## GPU 范围、失败与成本

GPU 扩样未做完，不能称 20 项 GPU 验收。已完整保存的只有瓶子姿态 1、0，各 12 s；
最后 1 s 位移约 0.000087／0.000081 mm，两项均通过原生末段位姿／速度窗口。
在 CPU 全部 20 项和原仓库轨迹已回答原始物体问题后，主动中止了额外 GPU 扩样。
瓶子下一姿态、罐子默认姿态、手机默认姿态的在途测量不计入完整样本。
三条退出记录为 KeyboardInterrupt，未报告容量溢出。没有遗留本轮仿真进程。

前面还保留了三次初始化适配失败：一次来源路径要求位于 CanonDex 仓库内；
两次因当前 RigidBodyView 不提供 get_sleep_thresholds。分别改为保留原资产来源路径、
通过 USD 读取默认睡眠参数后解决；这些失败均未开始显式物理测量，不归因于物体不稳定。

本轮九次原生程序调用：三次完整 CPU、三次主动中止的 GPU、三次初始化失败。
已确认完成的显式物理步下界为 66,150：CPU 60,000 静置步，GPU 6,000 完整静置步，
六次自由落体共 150 步。GPU 在途未保存步和框架内部初始化步未知，不伪报精确总成本。
全部失败、轨迹、日志、脚本快照保留在独立 runs 目录；哈希见审计 JSON。

## 复核与边界

诊断入口：[check_canondex_native_rest.py](../scripts/check_canondex_native_rest.py)。例如：

```bash
.venv/bin/python scripts/launch_canondex_support.py \
  --log runs/native_bottle_cpu_NEW.log \
  --native-python /home/wangrenpeng/boya-inhand-wm/.venv/bin/python \
  scripts/check_canondex_native_rest.py \
  --adapter downloads/canondex_support_adapter_20261024_v2 \
  --object dgn_bottle --device cpu --pose-set all \
  --output runs/native_bottle_cpu_NEW
```

新目录要求为空。CPU 输出目录为 `runs/canondex_native_{bottle,can,phone}_cpu_v3_20261025/`。
每姿态 NPZ 含逐步时间、XYZ/XYZW 位姿及六维速度，另有地面／机器人接触计数。
各输出 `script_at_run.py` 与记录哈希一致；CanonDex 核心源在各成功／中止场景与最终检查时一致。
最终观察到的 CanonDex HEAD 为 `d683807e19b683212289e9f708574e3b21ccb12b`；本项目未写入该仓库。
与前一份支撑 trace 比对，28 个生产源码／配置哈希未变；未修改静止门槛，也没有训练。

审计：[canondex_native_rest_2026-10-25.json](../references/canondex_native_rest_2026-10-25.json)。
本轮证明原生资产既有初始倒伏，也有极小末段运动与速度判据失败；
未定位本项目 Warp 支撑漂移的唯一根因，也未将其修复。
