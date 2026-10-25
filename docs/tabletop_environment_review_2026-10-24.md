# 六个抓取/操作环境如何初始化桌面物体

2026-10-24。按用户要求，扩展到六个官方环境的固定源码，核对36个文件，
并执行独立物体/桌面静置对照。没有重装其他环境，没有启动训练，也没有改默认桌面或静止守卫。
这轮只回答静置问题，不用抓取成功代替静置验收。

## 结论与本项目差异

其他环境能够让桌面物体落稳，不依赖普遍把抓取物体焊住。常见做法是：
用明确的动态碰撞体与静态桌面，选择合理的初始支撑朝向，再直接放置或先落稳并缓存状态。
PhysX还提供自动休眠，但本轮多个MuJoCo片段没有开启休眠，也能落稳。

本项目保留了扫描网格的整物体凸包、随机roll/pitch（半宽0.15 rad，约8.6°）、
统一名义质量及推断惯量，并使用自己的严格连续速度窗口。它与规则方块水平放置的演示条件不同。
这些差异不证明本项目所有运动都合理，也不证明Warp可以普遍保持任意物体静止。

新对照确认：**支撑碰撞体的几何会显著影响本机Warp的落稳结果**。
对原清洁剂瓶初态，仅改变箱体桌面的厚度，就能让两个样本落稳，同时让第三个样本漂移增大。
CPU对应结果基本不变。因此它是碰撞/支撑计算数值敏感性的证据，尚未定位到GJK、EPA、
接触流形或约束求解中的具体环节，不能把改薄桌面当作整体修复。

## 官方源码逐项核查

| 环境 | 物体与桌面 | 初始化实际行为 | 对静止的帮助与边界 |
| --- | --- | --- | --- |
| robosuite Lift / MuJoCo | 半边长2–2.2 cm的box；有限box桌面，桌板厚5 cm | 按bottom_offset放置，只绕z随机；默认还留1 cm落差；物体有free joint | 几何简单、初始支撑朝向明确；并未保证回合第一步已经绝对静止，也没有通用速度守卫 |
| MetaWorld PickPlace v3 / MuJoCo | 任务实际使用直立cylinder，显式质量0.75 kg及惯量；桌面碰撞box厚0.92 m | 固定初始姿态，只采样xy；物体自由关节阻尼和armature显式为0 | 规则平底碰撞体；不是扫描网格。这个厚桌面例子也能稳定，不能说厚箱体一律错误 |
| Gymnasium Robotics FetchPickAndPlace / MuJoCo | 边长5 cm的box、质量2 kg；自由关节阻尼0.01；有限box桌面 | setup推进10×20个子步（0.4 s），随后保存初始qpos/qvel；reset恢复该状态，只改物体xy | 明确缓存已经经过物理准备的状态；不是每回合把所有物体从任意倾斜位姿直接放上去 |
| MuJoCo Playground PandaPickCube | 4×4×6 cm的box，自由关节；plane支撑 | home姿态水平、零初速，只改xy；本次固定版本默认 `impl="warp"`，5 ms步长 | 同样使用Warp也能训练这种任务。目标mocap是无碰撞标记，实际物体是动态刚体 |
| ManiSkill PickSingleYCB / SAPIEN PhysX | 官方预处理 `collision.ply` 多凸块，桌面box | 用碰撞网格最低点求z，锁定初始x/y旋转，仅随机xy/yaw；reset清理动态速度 | 标准动态物体，并非焊住。SceneConfig明确设置 `sleep_threshold=0.005`；该值是PhysX能量门槛，不能当成本项目速度容差 |
| IsaacLab contrib FrankaCubeLift / PhysX | 官方DexCube USD资产、静态桌面；对象重力开启 | 默认物体高度及姿态固定，只采样位置；对象求解迭代16/1 | 任务没有显式覆盖sleep_threshold，配置为None时保留USD/引擎属性；未检查实际USD，不能宣称该对象一定用某个休眠值 |

固定提交及直接源码入口：

- robosuite `5ce6643f3092639d08f7b0f90ed1c6a84f50552c`：
  [Lift](https://github.com/ARISE-Initiative/robosuite/blob/5ce6643f3092639d08f7b0f90ed1c6a84f50552c/robosuite/environments/manipulation/lift.py)、
  [PrimitiveObject](https://github.com/ARISE-Initiative/robosuite/blob/5ce6643f3092639d08f7b0f90ed1c6a84f50552c/robosuite/models/objects/generated_objects.py)。
- MetaWorld `c0dafaf1557f31cad3b96ba2b62462f45638f5a5`：
  [物体XML](https://github.com/Farama-Foundation/Metaworld/blob/c0dafaf1557f31cad3b96ba2b62462f45638f5a5/metaworld/assets/sawyer_xyz/sawyer_pick_place_v3.xml)、
  [支撑碰撞体](https://github.com/Farama-Foundation/Metaworld/blob/c0dafaf1557f31cad3b96ba2b62462f45638f5a5/metaworld/assets/scene/basic_scene.xml)。
- Gymnasium Robotics `b8da02a89191daf8f004e7f7510ff655f7a90100`：
  [Fetch reset/setup](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/b8da02a89191daf8f004e7f7510ff655f7a90100/gymnasium_robotics/envs/fetch/fetch_env.py)、
  [自由物体与桌面](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/b8da02a89191daf8f004e7f7510ff655f7a90100/gymnasium_robotics/envs/assets/fetch/pick_and_place.xml)。
- Playground `12ad7f3842791ced39f27e5ac96d066bbe361653`：
  [PandaPickCube](https://github.com/google-deepmind/mujoco_playground/blob/12ad7f3842791ced39f27e5ac96d066bbe361653/mujoco_playground/_src/manipulation/franka_emika_panda/pick.py)、
  [box定义](https://github.com/google-deepmind/mujoco_playground/blob/12ad7f3842791ced39f27e5ac96d066bbe361653/mujoco_playground/_src/manipulation/franka_emika_panda/xmls/mjx_single_cube.xml)。
- ManiSkill `62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3`：
  [YCB放置](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/tasks/tabletop/pick_single_ycb.py)、
  [碰撞加载器](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/utils/building/actors/ycb.py)、
  [SceneConfig](https://github.com/mani-skill/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/utils/structs/types.py)。
- IsaacLab `88f48962e53c003b6eb331d8e70c76515ba724a1`：
  [contrib CubeLift](https://github.com/isaac-sim/IsaacLab/blob/88f48962e53c003b6eb331d8e70c76515ba724a1/source/isaaclab_tasks/isaaclab_tasks/contrib/lift/config/franka/joint_pos_env_cfg.py)、
  [PhysX刚体属性](https://github.com/isaac-sim/IsaacLab/blob/88f48962e53c003b6eb331d8e70c76515ba724a1/source/isaaclab_physx/isaaclab_physx/sim/schemas/schemas_cfg.py)。

旧的[五项目reset核查](reset_reference_review_2026-10-23.md)及
[DexGraspBench静置实测](dexgraspbench_rest_2026-10-24.md)继续保留。
DexGraspBench全局关闭重力、桌面评估再施加物体外力，不能直接作为普通重力下静置的证明。

## 休眠与固定物体的区别

[PhysX官方说明](https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/docs/RigidBodyDynamics.html#sleeping)
描述的休眠是在低动能持续一段时间后停止积分，受到相互作用时唤醒，是标准引擎机制。
它与把物体焊在桌上或播放给定物体轨迹不同，也不保证任意非平衡位姿都会立即静止。

[MuJoCo的sleep选项](https://mujoco.readthedocs.io/en/stable/XMLreference.html#option-flag-sleep)
默认关闭。本机3.16.0核对默认enableflags=0、sleep_tolerance=0.001；
已安装Warp支持Newton求解器下的休眠，但没有实现noslip。
本项目以及下面全部新静置实验都没有开启休眠，没有在落稳过程中清零qvel。
不将休眠或其他物理设置写入默认模型来绕过训练守卫。

## 实测一：四个源码物体/支撑片段

脚本 `scripts/compare_reference_tabletop_rest.py`。
直接提取Fetch、MetaWorld、Playground的物体及支撑定义；robosuite按源码生成一个
半边长2.1 cm的具体实例，处于其随机尺寸范围内。保持各片段的原物理设置，去掉视觉和机器人，
在本机MuJoCo3.16 CPU及Warp分别运行5 s，各测yaw=0、0.3、π/4、1.7，共16例/后端。
其中额外yaw用于诊断，不声称全部属于各任务原初始化分布；Fetch先按原方法推进0.4 s并缓存。

| 片段 | CPU达到原速度窗口 | Warp达到原速度窗口 | CPU最后1 s最大位移mm | Warp最后1 s最大位移mm |
| --- | ---: | ---: | ---: | ---: |
| FetchPickAndPlace | 4/4 | 4/4 | <0.000001 | 0 |
| MetaWorld PickPlace | 4/4 | 4/4 | 0.002885 | 0.002359 |
| Playground PandaPickCube | 4/4 | 4/4 | <0.000001 | <0.000001 |
| robosuite Lift实例 | 4/4 | 3/4 | <0.000001 | 0.326931 |

唯一未通过者为robosuite片段yaw=0，几乎纯竖直振动，最后1 s有27个子步无接触，
峰值线速约37.96 mm/s。CPU无此现象。此结果不能称原生robosuite完整环境故障，
因为机器人/其他场景组件已省略，且测试后端是本机Warp。
所有CPU例及其余15个Warp例，最后1 s全部速度采样也都满足原线/角速阈值。

本轮没有安装或启动这四个完整机器人环境；实测范围严格限定为来源明确的物体/支撑片段。
结果在 `runs/reference_tabletop_rest_{cpu,warp}_20261024/`，含模型XML、逐步轨迹和支持力。

## 实测二：ManiSkill同款清洁剂瓶碰撞资产

官方资产包固定数据集提交 `a1988e0918a9a1f2a9cb46ad7984efc3d422ac63`，
完整下载26,229,037字节并计算SHA-256
`1551724fd1ac7bad9807ebcf46dd4a788caed5c9499c1225b9bfa080ffbefcb3`，与固定源码声明完全一致。
清洁剂瓶 `collision.ply` 为6个连通凸块；官方资产还调整了对象坐标定义，不能直接替换本项目网格。

脚本 `scripts/compare_maniskill_collision_asset.py` 将该资产移植到MuJoCo，
使用本项目原厚箱体桌面、1 ms步长和接触参数。保持官方density=1000，
尺度1/1.2的质量分别约0.908/1.569 kg；与本项目名义质量不同，不能与旧world直接比较因果。
每尺度测yaw=0/0.3。另把相同顶点合并成单个凸包，显式保留六凸块模型的质量、COM与惯量，
用来检验“多凸块一定更稳”的假设。这不是原生SAPIEN/PhysX实测。

| 表示 | CPU速度窗口 | Warp速度窗口 | CPU最后1 s最大位移mm | Warp最后1 s最大位移mm |
| --- | ---: | ---: | ---: | ---: |
| 官方六凸块 | 4/4 | 2/4 | 0.032208 | 0.060660 |
| 相同惯量的合并单凸包 | 4/4 | 4/4 | 0.002659 | 1.830609 |

单凸包的4/4只表示5 s内曾达到连续速度窗口；尺度1.2/yaw0随后仍有1.83 mm运动。
不能由“曾通过守卫”推出后续永不移动。六凸块在这组测试里也没有普遍消除严格失败。
同款官方碰撞资产底部也并非理想平面，不能简单推断其他环境都把底部磨平了。

进一步只把桌面碰撞体总厚度从0.6 m改为0.05 m，保持表面高度0.6 m、
xy位置、水平范围和全部其他参数不变：Warp六凸块变为4/4通过、最大末段位移0.039850 mm；
单凸包仍4/4通过，最大末段位移从1.830609降到0.048199 mm。CPU对应结果基本不变。
这是受控的支撑几何数值敏感性对照，不是默认模型变更。

正式对照目录：

- `runs/maniskill_collision_asset_{cpu,warp}_original_table_20261024/`
- `runs/maniskill_collision_asset_{cpu,warp}_thickness_control_20261024/`

较早的 `runs/maniskill_collision_asset_{cpu,warp}_20261024/` 使用薄桌板且xy位置不同，
作为探索记录保留，不用它证明厚度的单因素影响。

## 实测三：原记录初态只改支撑厚度

脚本 `scripts/compare_recorded_support_thickness.py`。
从此前4096-world记录取3个清洁剂瓶及糖盒/积木对照，保留各自物体初态、质量倍率、
惯量、网格、摩擦与接触参数，建立独立物体/桌面场景；Warp显式使用此前的`support_v1`候选。
分别使用原总厚0.6 m箱体和总厚0.05 m箱体，支撑表面高度和xy不变，各自由积分5 s。

以下为最后1 s最大位移mm：

| 原world/对象 | CPU厚箱体 | CPU薄箱体 | Warp厚箱体 | Warp薄箱体 | 薄箱体下原速度窗口 |
| --- | ---: | ---: | ---: | ---: | --- |
| 863 清洁剂瓶1.2 | 0.000776 | 0.000776 | 5.845298 | 0.003725 | 通过 |
| 358 清洁剂瓶1.2 | 0.000776 | 0.000776 | 8.464172 | 0 | 通过 |
| 3199 清洁剂瓶1.2 | 0.000776 | 0.000776 | 4.303353 | 8.467233 | 未通过 |
| 595 糖盒1.0 | 2.531819 | 2.531819 | 2.695516 | 2.357332 | 未通过 |
| 3177 积木G0.8 | 0.000030 | 0.000030 | 0.098789 | 0.126864 | 未通过 |

两种厚度下，所有样本最后1 s均有接触记录。厚度变化不等于恢复了所有静止状态：
world3199变差，糖盒CPU本身仍有运动，积木的微小运动也未消除。
因此不能写入“换薄桌面即修复”，更不能用两例改善启动原全量训练。

这是独立物体场景，不是原4096-world整批重放。模型经MJCF导出/重编译，
物理属性检查采用rtol=2e-5；两种厚度共享相同导出模型，允许判断该对照中的厚度影响，
不能把结果称为原GPU轨迹的逐位重现。原多世界几毫米漂移和零约束力子步的证据继续保留。

结果：`runs/recorded_support_thickness_{cpu,warp}_20261024/`。

## 后续应该借鉴什么

1. 使用同一物体、同一初态、同一碰撞体和物理参数核对CPU/Warp支撑结果，
   把GJK/EPA/流形/约束力中的差异定位清楚；厚度试验只是缩小范围，不是最终修复。
2. 核对资产的坐标、COM、真实支撑朝向与碰撞表示；若尝试预落稳缓存，必须保留全部对象、
   明确记录为工程协议，不能静默取消原分布或在等待过程中清零实际速度。
3. 分开报告明显位移、末段微振动、曾通过速度窗口和最终返回状态。
   继续保留原严格守卫，不把参考环境不同的门槛拿来直接覆盖。

没有再次扫描摩擦、阻尼、积分器、腕增益或接触时间常数，没有固定两腕。
CPU抓取基线仍是独立工程参考，不能替代此处的静置修复或原论文学习结果。

## 复跑与验证

```bash
.venv/bin/python scripts/compare_reference_tabletop_rest.py \
  --backend cpu --output runs/NEW_reference_cpu
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/compare_reference_tabletop_rest.py \
  --backend warp --output runs/NEW_reference_warp

PYTHONPATH=downloads/dexgraspbench_rest_20261024/vendor \
  .venv/bin/python scripts/compare_maniskill_collision_asset.py \
  --backend cpu --output runs/NEW_asset_cpu
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=downloads/dexgraspbench_rest_20261024/vendor \
  .venv/bin/python scripts/compare_maniskill_collision_asset.py \
  --backend warp --table-halfheight 0.025 --output runs/NEW_asset_thin_warp

CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/compare_recorded_support_thickness.py \
  --data-root /mnt/public/datasets/BoyaBlindGrasp --backend warp \
  --collision-kernel support_v1 --output runs/NEW_recorded_support_warp
```

输出目录须不存在。源文件和下载资产在忽略的 `downloads/tabletop_environment_review_20261024/`；
trimesh使用之前隔离解包的wheel，没有安装包变更。完整来源、文件哈希、轨迹与日志审计见
`references/tabletop_environment_review_2026-10-24.json`。新克隆不含这些本地下载和记录。
本轮验证为上述CPU/GPU独立动力学实验、有限状态/容量检查和Ruff/diff检查，
未重复训练回归；28个生产源码/默认配置哈希与此前审计一致。
