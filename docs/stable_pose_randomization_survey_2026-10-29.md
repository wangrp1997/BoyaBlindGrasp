# 全对象稳定姿态随机化调查（2026-10-29）

用户将目标明确为：所有对象都覆盖合理的离散稳定摆放，每回合在线选择摆放并随机偏航；先调查方案，后续再考虑重开训练。当前教师保持原配置继续，本次没有修改生产复位代码、加载新姿态库或启动新训练。

## 建议

对每个物体和尺度建立经过物理验证的候选支撑姿态集合。训练每次 reset 时在线随机选取一个支撑姿态，再随机偏航 [-π, π] 和原 x/y 位置。计算该姿态的最低碰撞支撑点来放置高度，按原物理落稳，只有通过原严格静止窗口才开始回合。

预先验证支撑姿态与每回合在线随机并不冲突：预先保存的是可用支撑方式，回合中仍实时采样姿态、偏航、位置和原有域随机参数，不固定训练姿态序列，也不重复使用同一份动态复位状态。

不统一硬设两个姿态。碗和盘子优先检查正放/倒扣；杯子还可能有多个由把手决定的侧放；盒子/骰子检查各可稳定支撑的面；瓶罐和细长工具检查真实可落稳的直立、侧放及翻面。球的旋转方向很多且常有几何等价，不能把方向聚类个数当作支撑面个数。每个尺度单独验收。

小幅 roll/pitch 扰动可以作为后续 ±3° 起步的对照选项，不能当成桌面上独立、长期保留的随机自由度；落稳后往往回到同一支撑面。第一版建议先增加支撑方式与偏航覆盖，倾斜扰动设为0。这个角度是本项目建议，不是论文公开参数。

## 原文与作者代码核对

| 来源 | 实际查到的初始化方式 | 对本项目的作用 |
| --- | --- | --- |
| 原盲抓反射论文，arXiv:2609.31323v1，IV-A | 写明物体姿态随机化；未给出支撑姿态分布、库大小及 roll/pitch 范围 | 不能声称原作者已经规定每物体只有两个姿态 |
| UniDexGrasp++，ICCV 2023，第3节及作者 reset 代码 | 原文让物体落到桌面形成姿态；代码按物体/尺度从记录中抽取 object_euler_xy，再独立随机偏航 | 最接近本次“离散支撑姿态＋连续偏航”方案；记录未必已经按支撑面去重 |
| UniDexGrasp，CVPR 2023，补充材料 Grasp Generation | 数据生成阶段先随机三维旋转，再让物体落到平面，随后生成并保存抓姿 | 支撑候选通过物理落稳来产生；不能把数据生成步骤直接说成每个训练回合都自由落体 |
| Dex-Net 2.0，RSS 2017，图2/3、表1及数据生成 | 建立稳定姿态集合，叠加桌面平面位置和角度采样 | 支持稳定支撑方式与平面随机化分开；该方法是平行夹爪，不能直接搬其成功率或控制 |

作者代码固定文件已按提交 `6c9e710b04769bf5d9765e3233820101cb3d718f` 再次下载核对，Git blob `fc518cdbafbf18e4a002c964e5b080d1fe8a0b17`；关键位置830–845行抽记录，875–878行随机偏航。作者代码另会将复位根速度置零；本项目仍保持真实物理落稳，不照搬这一处理来满足静止判据。

- [See to Reach, Feel to Grasp: Learning A Blind Grasp Reflex for Anthropomorphic Robotic Hands](https://arxiv.org/abs/2609.31323)，arXiv:2609.31323v1。
- [UniDexGrasp++: Improving Dexterous Grasping Policy Learning via Geometry-Aware Curriculum and Iterative Generalist-Specialist Learning](https://openaccess.thecvf.com/content/ICCV2023/html/Wan_UniDexGrasp_Improving_Dexterous_Grasping_Policy_Learning_via_Geometry-Aware_Curriculum_and_ICCV_2023_paper.html)，ICCV 2023; arXiv:2304.00464。
- [UniDexGrasp: Universal Robotic Dexterous Grasping via Learning Diverse Proposal Generation and Goal-Conditioned Policy](https://arxiv.org/abs/2303.00938)，CVPR 2023; arXiv:2303.00938。
- [Dex-Net 2.0: Deep Learning to Plan Robust Grasps with Synthetic Point Clouds and Analytic Grasp Metrics](https://arxiv.org/abs/1703.09312)，RSS 2017; arXiv:1703.09312。
- [UniDexGrasp++ 作者固定版本代码](https://github.com/PKU-EPIC/UniDexGrasp2/blob/6c9e710b04769bf5d9765e3233820101cb3d718f/dexgrasp/tasks/shadow_hand_grasp.py#L830)。

原文/代码下载到 `runs/multistable_pose_paper_sources_20261029/`，下载来源、PDF及代码SHA256、固定版本验证记录保存在调查JSON中。此前网页工具未返回可用的引用结果，因此本次依据是实际下载的原文及作者代码，不沿用未核验的网页引用。

## 全79类、237变体首轮物理初筛

运行 `runs/multistable_pose_all237_gpu1_20261029_v1/`，GPU1，237世界，每世界固定一个物体/尺度。完成7轮：原参考姿态、绕世界x翻转180°、绕x/y各正负90°、1组均匀SO(3)随机朝向。原先给脚本预留8组SO(3)探索预算，本次初筛在第一组结束后主动停止；完成范围以 `screening_scope.json` 和7份trial记录为准，其余探索未执行。

总计1659次投放，1585次通过、74次未过。通过后按物体系桌面向上方向聚类，角距阈值10°，共1079组候选方向；237个变体均至少两组。候选保留原始投放、接受时刻完整qpos/qvel、未过投放实际末状态、源网格哈希及坐标中心。

每个候选仍必须连续2s保持在0.5mm/0.5°内，逐0.5ms检查，不裁速度、不锁物体、不筛掉物体类别。本次探索等待最少4s、最多12s，长于当前正式配置的最少0.2s、最多5s；通过本次窗口不等于已经通过正式复位时限，也不保证随后任意时长都不漂移。

下表是有限采样的**方向聚类数量**，不是穷尽的稳定支撑面数，更不是抓取成功率。球、弹珠、曲面水果等可能出现几何等价或连续稳定方向，正式池还需要按实际几何/对称性整理。当前候选库标记 `production_compatible=false`。

| 物体 | 0.8尺度候选方向 | 1.0尺度候选方向 | 1.2尺度候选方向 |
| --- | ---: | ---: | ---: |
| 002_master_chef_can | 7 | 6 | 5 |
| 003_cracker_box | 4 | 5 | 4 |
| 004_sugar_box | 4 | 4 | 4 |
| 005_tomato_soup_can | 6 | 5 | 4 |
| 006_mustard_bottle | 4 | 4 | 6 |
| 007_tuna_fish_can | 6 | 7 | 7 |
| 008_pudding_box | 4 | 5 | 6 |
| 009_gelatin_box | 4 | 5 | 5 |
| 010_potted_meat_can | 4 | 4 | 4 |
| 011_banana | 2 | 2 | 2 |
| 012_strawberry | 5 | 4 | 5 |
| 013_apple | 6 | 5 | 4 |
| 014_lemon | 5 | 4 | 4 |
| 015_peach | 3 | 5 | 3 |
| 016_pear | 3 | 4 | 3 |
| 017_orange | 5 | 6 | 5 |
| 018_plum | 5 | 6 | 5 |
| 019_pitcher_base | 4 | 4 | 3 |
| 021_bleach_cleanser | 5 | 3 | 2 |
| 022_windex_bottle | 3 | 3 | 3 |
| 024_bowl | 2 | 2 | 2 |
| 025_mug | 4 | 4 | 4 |
| 026_sponge | 2 | 2 | 2 |
| 027_skillet | 4 | 4 | 4 |
| 028_skillet_lid | 3 | 4 | 2 |
| 029_plate | 2 | 2 | 2 |
| 030_fork | 2 | 2 | 2 |
| 031_spoon | 2 | 2 | 2 |
| 032_knife | 2 | 2 | 3 |
| 033_spatula | 2 | 2 | 2 |
| 035_power_drill | 3 | 4 | 3 |
| 036_wood_block | 4 | 5 | 4 |
| 037_scissors | 2 | 2 | 2 |
| 038_padlock | 5 | 4 | 4 |
| 040_large_marker | 5 | 6 | 6 |
| 042_adjustable_wrench | 2 | 2 | 2 |
| 043_phillips_screwdriver | 6 | 5 | 6 |
| 044_flat_screwdriver | 7 | 5 | 5 |
| 048_hammer | 4 | 3 | 3 |
| 050_medium_clamp | 4 | 4 | 4 |
| 051_large_clamp | 2 | 2 | 3 |
| 052_extra_large_clamp | 2 | 2 | 2 |
| 053_mini_soccer_ball | 5 | 3 | 3 |
| 054_softball | 5 | 7 | 5 |
| 055_baseball | 6 | 7 | 7 |
| 056_tennis_ball | 7 | 7 | 7 |
| 057_racquetball | 7 | 7 | 5 |
| 058_golf_ball | 7 | 7 | 7 |
| 059_chain | 2 | 2 | 2 |
| 061_foam_brick | 4 | 6 | 6 |
| 062_dice | 6 | 6 | 6 |
| 063-a_marbles | 3 | 4 | 4 |
| 063-b_marbles | 7 | 6 | 6 |
| 065-a_cups | 6 | 6 | 6 |
| 065-b_cups | 6 | 7 | 7 |
| 065-c_cups | 6 | 6 | 4 |
| 065-d_cups | 6 | 5 | 6 |
| 065-e_cups | 6 | 6 | 5 |
| 065-f_cups | 3 | 6 | 5 |
| 065-g_cups | 7 | 6 | 7 |
| 065-h_cups | 7 | 7 | 7 |
| 065-i_cups | 7 | 7 | 7 |
| 065-j_cups | 6 | 6 | 5 |
| 070-a_colored_wood_blocks | 6 | 6 | 6 |
| 070-b_colored_wood_blocks | 6 | 6 | 6 |
| 071_nine_hole_peg_test | 6 | 5 | 6 |
| 072-a_toy_airplane | 5 | 5 | 4 |
| 072-b_toy_airplane | 2 | 2 | 2 |
| 072-c_toy_airplane | 7 | 7 | 5 |
| 072-d_toy_airplane | 6 | 7 | 6 |
| 072-e_toy_airplane | 4 | 3 | 5 |
| 073-a_lego_duplo | 4 | 4 | 4 |
| 073-b_lego_duplo | 6 | 6 | 6 |
| 073-c_lego_duplo | 6 | 6 | 6 |
| 073-d_lego_duplo | 6 | 5 | 6 |
| 073-e_lego_duplo | 4 | 4 | 4 |
| 073-f_lego_duplo | 6 | 6 | 6 |
| 073-g_lego_duplo | 3 | 3 | 3 |
| 077_rubiks_cube | 6 | 6 | 6 |

## 后续接入范围与准入检查

1. 先整理候选支撑方式、处理球等的几何对称性；对全237变体在原5s复位时限和原域随机参数下复测，另检查接受后自然静置。没有通过的仅是不采用该初态，物体/尺度本身保留；失败姿态和次数保存。
2. 给 `support_poses.py` 增加明确版本的多姿态模式，记录每变体候选列表/数量及库哈希，绑定源CAD、坐标中心和碰撞代理。旧单姿态模式保留；新旧检查点明确区分，不能改同名文件后静默续接。
3. CPU `task.py` 与 GPU `warp_task.py` 在每次reset时按物体→尺度→支撑方式抽样，再独立采样偏航和原位置随机。初版在去重后的有效支撑方式间均匀抽样，避免自由落体的大支撑面频率主导。该权重是本项目设计，之后可与自然落稳概率做对照。
4. 复位缓冲仍实时产生、每份只用一次。新姿态索引及采样分布只用于诊断/统计，不加入盲学生输入。原奖励、物理、PCA、臂手控制、79类/237变体和扰动概率0保持当前设置，便于判断姿态分布的影响。
5. 若某次随机初态未过静止窗口，保持物体/尺度和本次其他域随机参数，只重采初态，限定次数并记录失败，超限明确报错；不得靠清零实测速度、排除困难物体或静默无限重试解决。
6. 新模式先完成CPU/GPU及部分复位隔离回归、完整237/4096世界复位检查，再做有限PPO运行验证；记录各物体×支撑方式尝试数、失败原因、抬升/保持与独立成功率。候选姿态稳定不代表当前固定接近方向下一定可抓。

## 训练处理建议

当前训练继续原单参考支撑面＋随机偏航。本轮不热改、不重开。后续如果切到多支撑姿态，建议建立独立新训练目录，可从新初始化开始，并保留当前教师作为对照；这是为了清楚比较训练分布，不意味着旧权重损坏或绝对不能迁移。开始前同时记录当前教师在原分布/新分布上的冻结评估，避免仅凭变化中的训练成功率下结论。

记录时当前训练PID1258878，阶段 `settling_reset`，已保存774更新/101539840交互。上述是运行状态记录；姿态候选没有接入。52份运行源码/配置/界面/姿态库文件与启动时的SHA256归档完全一致。

Ruff及Python语法检查通过，实际物理初筛完成。没有修改生产任务，因此本次不声称完成新模式集成回归或4096世界准入；没有把候选摆放验收称为学习成功。

完整调查与文件哈希：`references/stable_pose_randomization_survey_2026-10-29.json`。
