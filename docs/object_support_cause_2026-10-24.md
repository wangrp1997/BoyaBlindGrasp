# 对象静置：支撑面选择差异与窄相接触遗漏

2026-10-24。已把三个明显漂移样本的主要原因定位到已安装 MuJoCo Warp 3.16.0
的多点接触面选择，与 MuJoCo CPU 3.16.0 的实现不同。另确认四个型号存在窄相漏接触，
支持力在这些帧归零。当前结果是原因诊断，没有修改默认任务、安装包或静止守卫，
也没有取得新的4096-world通过结果。

## 同状态、独立场景对照

从 `runs/initial_object_motion_4096_20261023/object_motion_1ms.npy` 取4 s时刻的物体位姿、
速度，采用已审计的同一质量倍率、惯量、质心、网格坐标和默认接触设置，继续模拟1 s。
每个场景只有原尺寸/位置的箱体桌面和一个自由刚体，不含机器人、策略或对象切换。
solver warmstart从零开始，因此不是原4096-world全状态重放。

物体位置变化为相对本次起始状态的最大距离，包含初始残余运动的消退：

| 样本 | CPU箱体桌面 | Warp箱体桌面 | Warp仅对齐CPU面选择 | Warp平面支撑诊断 |
| --- | ---: | ---: | ---: | ---: |
| 积木G/world745 | 0.969 mm | 22.025 mm | 0.887 mm | 0.942 mm |
| 泡沫砖/world579 | 0.666 mm | 8.668 mm | 0.666 mm | 0.666 mm |
| 布丁盒/world764 | 0.489 mm | 8.359 mm | 0.489 mm | 0.489 mm |

GPU使用物理卡1（进程中 `cuda:0`），每条轨迹1000个1 ms物理步。CPU额外采用
`tolerance=1e-6` 与Warp的容差下限对齐，三条位移仍约0.969/0.666/0.489 mm，
没有复现Warp基线的毫米至厘米级持续漂移。

平面只用于绕过box–mesh通用凸体碰撞路径。它改变了有限桌面的几何语义，
不能直接作为默认场景修复，也不能用于宣称全部对象已通过静止验收。

## 已验证的代码差异：首个匹配与最佳匹配

本机 `.venv/lib/python3.12/site-packages/mujoco_warp/_src/collision_gjk.py`：

- `FACE_TOL=cos(0.0889)`，面匹配角度约5.094°。
- `_aligned_faces` 遍历候选，找到第一个 `dot < -FACE_TOL` 的面就返回。
- `multicontact` 使用该面做裁剪及逐点深度；`collision_convex.py` 从裁剪后的witness差
  生成接触法向。

而[官方MuJoCo 3.16.0 `alignedFaces`](https://raw.githubusercontent.com/google-deepmind/mujoco/3.16.0/src/engine/engine_collision_gjk.c)
遍历全部候选，以最小点积选择最平行的一对面。这是实际算法差异，
不能把它概括成CPU/GPU浮点轨迹自然分叉。

扫描网格含多个邻接小面。在原Warp初始状态中，积木的接触法向为
`[0.065616, -0.020038, 0.997644]`，偏离竖直约3.93°，与某个网格面法向一致；
CPU同状态接触法向几乎竖直。原Warp轨迹法向水平分量最大为积木0.0691、
泡沫砖0.0236、布丁盒0.0276。

`scripts/diagnose_object_support.py --best-aligned-face` 仅在独立进程内把面选择改为
与CPU一致，保留原匹配阈值、所有物理参数和网格。表中的三条明显漂移随之降至CPU附近。
这验证了错误候选面选择对这些样本的影响，不是默认修复部署。

此前单独采用历史较小的面匹配角度0.0016 rad，也把三条位移降到
2.979/0.667/0.561 mm，但不如直接对齐CPU选择规则完整。
该分支仅作定位，不能据此选定新的全局阈值。

## 第二个独立问题：窄相漏掉支撑

原箱体桌面Warp轨迹中，积木/泡沫砖/杯子/飞机A分别有38/15/85/30个子步没有接触。
把每个对应的**步前物体位姿、速度**交给CPU，全部仍有支撑接触。
仅对齐最佳面选择后，积木仍有114个漏接触子步，说明面选择并未解决另一类失败。

对四型号各取前三个失败状态，共12帧，重新调用原始Warp `forward`：

- 每帧广相均找到一个碰撞对；窄相返回0个接触。
- 每帧物体 `qfrc_constraint` 六个分量均为0。
- 同状态CPU仍有3或4个接触。飞机的CPU穿透约24–34微米，积木约0.96–1.04 mm。
- 只打印原函数返回值的包装确认，这12帧都在GJK阶段返回小正距离，
  `needs_epa=false`，没有进入EPA；该结果不能归因到EPA的退化四面体分支。
- 原始GJK结果均为 `dim=3, separated=false`，残余正距离约1.48–17.97微米，
  大于默认入口阈值1微米。将冻结探针的迭代预算从35增至70，12帧返回值完全不变，
  不支持单纯增加迭代预算作为解决办法。

本机 `gjk_phase` 的拒绝条件是 `result.dist > tolerance or result.dim < 2 or result.separated`；
零margin/gap下这些正距离随后被丢弃。直接阻断条件已确定，
具体GJK内部哪个终止条件/数值运算产生该残差，以及可接受修复仍需继续核对，
不能仅凭一个历史issue号认定原因已经完全相同。

飞机原箱体诊断位移只有0.066 mm，但支持力曾归零、竖直加速度达到重力加速度；
平面支撑下无漏接触，1 s位移约0.000954 mm。该机制解释了为什么严格速度守卫可能失败，
同时可见位姿变化很小。芥末瓶也保留小幅周期运动，不能以一个“滑走”概括所有失败。

## 网络核查及排除边界

- [官方Warp差异文档](https://mujoco.readthedocs.io/en/latest/mjwarp/index.html#differences-from-mujoco)
  说明容差下限和warmstart差异；本轮CPU容差对照与独立场景没有支持它们作为明显漂移主因。
- [MuJoCo #3691](https://github.com/google-deepmind/mujoco/issues/3691)
  报告编译多边形前三个顶点近共线导致错误法向，已由Newell法修正。
  本轮三个初始接触对应的面均为三角形，存储法向与独立Newell法向角差约
  `1e-5°`量级，没有复现该issue的错误面法向机制；不推广到全部237网格。
- [Warp #1526](https://github.com/google-deepmind/mujoco_warp/issues/1526)
  和[修复 #1532](https://github.com/google-deepmind/mujoco_warp/pull/1532)
  是相关退化接触历史。12个探针未进入EPA，因此本轮不把它当作已确定根因。
- [Warp #1546](https://github.com/google-deepmind/mujoco_warp/issues/1546)
  的公共平移精度修正已经体现在本机碰撞源码的pair-local origin处理中。
- [MuJoCo慢滑说明](https://mujoco.readthedocs.io/en/stable/modeling.html#cslowslippage)
  描述软接触并不保证严格零滑速。它不能代替对上述选面差异和支撑漏检的排查。

官方源码通过网页读取；直接下载失败，不虚报已下载源码的字节哈希。
安装包本机源文件哈希、固定运行产物和脚本哈希见同名references JSON。

## 重放和验证

```bash
CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/diagnose_object_support.py \
  --output runs/FRESH_SUPPORT_BASELINE
CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/diagnose_object_support.py \
  --cases box --best-aligned-face --output runs/FRESH_SUPPORT_BEST_FACE
.venv/bin/python scripts/analyze_object_support.py \
  runs/object_support_cause_20261024_v1 runs/object_support_cause_20261024_controls \
  runs/object_support_cause_20261024_bestface_v2 --output runs/FRESH_SUPPORT_ANALYSIS.json
CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/probe_object_support.py --trace-phases \
  --output runs/FRESH_SUPPORT_PHASES.json
```

这批命令依赖原始4 s记录与惯量审计；新克隆需要原数据和运行产物。
新增三个诊断脚本，实际CPU/CUDA诊断与Ruff检查通过。默认任务/控制行为未改，
本轮不重复完整pytest或启动PPO。后续应优先形成可审查的碰撞兼容修复，
保留全对象、严格守卫和原桌面几何，再做4096-world验收。
