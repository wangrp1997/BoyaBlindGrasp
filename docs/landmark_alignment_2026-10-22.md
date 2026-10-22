# 人机关键点对应图与手根对照

日期：2026-10-22。目的：将重定向中的结构、坐标和目标函数假设画出来，
用小对照区分手根处理的影响。**重定向质量仍未完全解决；默认配置和正式先验没有变更。**

![DexYCB 与 Boya 的关键点对应](landmark_correspondence_2026-10-22.png)

可放大查看 [原图](landmark_correspondence_2026-10-22.png)、
[PDF](../runs/retargeting_2026-10-22/landmark_correspondence.pdf) 和
[四种手根处理的 CAD 姿态对照](../runs/retargeting_2026-10-22/root_alignment_comparison.png)。
人手来自真实 DexYCB 21 点标注；没有生成或臆造人手皮肤网格。
Boya 使用现有真实 CAD。所有姿态是直接指定关节角的运动学诊断，不是物理抓取。

## 图中能确认什么

- A：比例 1.0 的人手原始相对几何，只去除相机刚体变换。
  样本从 07/08 号受试者中按源四指最伸直选择，未根据重定向结果挑选。
- B：Boya 中立位的当前 21 个 body 原点；橙色菱形是未纳入该 21 点表示的 base 关节。
  编号/颜色表示当前代码对应，不代表人机解剖位置已经标定。
- C：仅使用四指 MCP 做刚体配准，不改变比例或指尖相对距离。
  本样本配准后 wrist 与 palm 原点相距约 48.1 mm；侧投影显示了深度方向的差异。
  **这是特定配准产生的数值，不能当作实际硬件安装误差，也不能直接写入掌心控制偏移。**
- D：完整 0–20 点对应表。DexYCB 的拇指名称原样使用 `mcp/pip/dip/tip`；
  不能仅凭这些名称把它们重新解释成已标定的 CMC/MCP/IP。

当前 Position 损失只拟合每指 `middle/distal/tip`，共 15 点。
MCP 与 wrist 没有直接进入该位置损失；默认逐骨目标则从 Boya 中立 MCP 重建。

## 关节链核查得到的具体修正

拇指链为：`palm → THJ4/thbase → THJ3/thproximal → THJ2/thmiddle → THJ1/thdistal → thtip`。
`thbase→thproximal` 相距 31.0 mm，但该偏移沿 THJ4 轴。
因此 THJ4 转动改变后续骨段方向，**不会平移 thproximal 原点**。
此前将它与四指一并推测为会平移，已由 FK 和新增回归检查推翻并纠正。

四指 `base→proximal` 偏移约 18.146 mm，包含垂直于 J4 轴的分量。
单独将各指 J4 从下限转到上限，当前 MCP 对应点的端点距离均约 **9.318 mm**。
所以“将每根手指固定在中立 MCP 起点”是目标构造假设，不能当成实际运动学不变量。
这个事实也不单独证明它就是碰撞首因。

保留 16 个独立手指、4 个 1:1 mimic 和真实角度边界。
离线新增的 6 个虚拟手根自由度不属于机器人硬件；运行时 UR6 + 两腕的 8 轴掌心控制不变。

## 固定尺度的小对照

从已有 07/08/09 号样本的 15 个序列各均匀选 5 帧：拟合数据 50 帧，验证数据 25 帧。
10 号受试者未使用。四组均使用原始人手相对几何、比例 1.0，不逐骨替换、不逐指 MCP 锚定：

1. `fixed_wrist`：把人手 wrist 原点直接对应固定 Boya palm。
2. `mcp_translation`：只按四指 MCP 的中心差整体平移。
3. `mcp_rigid`：按同四点拟合旋转和平移，禁止缩放与镜像。
4. `free_root`：同一 Position 损失，额外优化官方实现提供的六自由度虚拟手根。

均共用 15 个拟合点、限位/mimic、无滤波、`normal_delta=0` 和相同收敛参数。
自由根的可达姿态集合更大，拟合误差降低本身不能证明解剖对应更正确。

新回代检查发现，历史 `ftol_abs=1e-10` 在一个已知可达的自由根样本上仍有约 0.168 mm 最大残差。
统一收紧四组到 `1e-12` 后，该样本约为 0.000027 mm。
本表使用收紧容差后的最终重跑，其他参数为 `ftol_rel=1e-8`、`xtol_rel=1e-6`、300 次预算。
适配器的既有默认容差仍为 `1e-10`；没有靠放宽回代测试阈值通过检查。
四组共 **300 次求解均收敛**，没有失败或预算耗尽。

下表仅为同一 25 帧验证数据。开口指标沿用“拇指到其他四指尖距离 ÷ 各自掌宽”，
与不经目标改造的源姿态对照；均值 MAE 为无量纲。骨方向误差在各自的离线掌坐标中比较。

| 手根处理 | 凸包相交 >2 mm | 开口 MAE | 开口有符号偏差 | 骨方向误差 | 四指 MCP RMSE | 15 点拟合 RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| 固定 wrist→palm | 12/25 | 0.1743 | -0.0176 | 48.64° | 24.55 mm | 27.60 mm |
| MCP 中心平移 | 10/25 | 0.1520 | -0.0940 | 24.03° | 3.38 mm | 15.87 mm |
| MCP 刚体配准 | 12/25 | 0.1874 | +0.0181 | 31.29° | 3.03 mm | 21.31 mm |
| 六自由度离线根 | 3/25 | 0.0535 | -0.0155 | 15.89° | 24.90 mm | 5.20 mm |

`fixed_wrist` 是本轮统一比例的控制组，**不是上一轮默认逐骨归一化的结果**。
历史默认输出在同一 25 帧有 13 帧 >2 mm，但其逐序列初始化帧更密，目标也不同，
只作背景参考，不能当本轮单因素对照。
本轮 25 帧来自 5 个验证序列，帧间相关，不据此宣称总体统计显著或全数据最优。
逐帧配对结果为：11 帧只在固定根下 >2 mm，2 帧只在自由根下 >2 mm，1 帧两者均 >2 mm。
其中一个序列从固定根 0/5 变为自由根 2/5；总体改善没有消除局部回退。
效果图因此同时包含固定根与自由根各自的最差验证样本。

## 结果意味着什么，仍缺什么

手根处理在这批数据上确实影响姿态：六自由度根减少深交，同时降低源对指开口误差，
没有出现单靠放大比例造成的大幅正向张手偏差。
但它的 MCP 误差仍约 25 mm；指端拟合改善没有证明整只手的解剖映射正确。
MCP 刚体配准的旋转也会受到人机掌骨布局差异影响，不能直接认定为标定旋转。

自由根条件在全部 75 帧中仍有 9 个 >2 mm 实例，每个最深接触对均有原三角面相交。
验证集中剩余三例可直接复核：

| 原 500 帧索引 | 源帧号 | 最深接触对 | 凸包数值 |
| --- | --- | --- | --- |
| 337 | 34 | rfbase / lfproximal | 约 5.05 mm |
| 343 | 51 | rfproximal / lfproximal | 约 3.32 mm |
| 374 | 71 | mfmiddle / rfmiddle | 约 2.84 mm |

这些实例部分关节接近限位；这只说明真实约束正在起作用，不能据此归咎于某一个关节。
三角面查询只证明最深接触对表面交叉，不提供真实实体穿透深度，也没有穷举全部连杆对。

下一步以自由根作为**离线候选**，优先核对拇指目标及这三例的指间几何/目标冲突，
同时检查拟合后 PCA 的闭合姿态覆盖。若需加入姿态正则或碰撞项，应单独标明 Boya 适配并做对照。
最终仍以同预算带先验/无先验 PPO 比较判断用途；不以静态完美姿态或手写抓取成功为训练前提。
目前没有正式 PCA 导出、新训练或学习抓取成功结论。

## 资料与复现

- [NVlabs 关键点顺序](https://github.com/NVlabs/dex-ycb-toolkit/blob/master/dex_ycb_toolkit/dex_ycb.py)。
- [dex-retargeting 固定版本离线示例](https://github.com/dexsuite/dex-retargeting/blob/3f56141bc8bd2760d5e452e382937269554ebb21/example/position_retargeting/hand_robot_viewer.py)：增加虚拟自由根。
- [同版本目标函数](https://github.com/dexsuite/dex-retargeting/blob/3f56141bc8bd2760d5e452e382937269554ebb21/src/dex_retargeting/optimizer.py) 与 mimic 适配。
- [目标取舍分析](https://star-xcd.github.io/retargeting/static/pdfs/Analyzing%20Key%20Objectives%20in%20Human-to-Robot%20Retargeting%20for%20Dexterous%20Manipulation.pdf)：形态、对指、方向与腕姿态的冲突。
- [Blind Grasp 原论文 IV-F](https://arxiv.org/html/2609.31323v1#S4.SS6)：PCA 允许策略偏离以补偿重定向误差。
- Boya：`assets/sources/ur16e_boya.urdf`、源 gs_s1 右手 xacro 与当前 MJCF；原工作区只读。

```bash
PYTHONHASHSEED=0 .venv/bin/python scripts/audit_landmark_alignment.py \
  --output runs/retargeting_2026-10-22/landmark_alignment.json
MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/render_landmark_correspondence.py \
  --report runs/retargeting_2026-10-22/landmark_alignment.json \
  --output docs/landmark_correspondence_2026-10-22.png
```

逐帧数据、姿态数组和 PDF 留在忽略的 `runs/`。
小型来源、结构、结果及图像哈希记录在 `references/landmark_alignment_2026-10-22.json`。
新增回归覆盖刚体变换无镜像/缩放、自由根 FK、mimic 链式梯度有限差分、可达姿态回代和关节轴运动。
最终完整回归为 **75 passed, 2 warnings in 49.20s**，启用物理 GPU 1；Ruff、pip check 通过。
两条为已有的 Warp 类型转换告警，本轮未修复。测试通过不等于重定向质量或学习抓取验收通过。
