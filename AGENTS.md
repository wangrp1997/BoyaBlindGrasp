# BoyaBlindGrasp 当前交接

更新：2026-10-26。仓库 `/home/wangrenpeng/BoyaBlindGrasp`，分支 `main`，
远端 <https://github.com/wangrp1997/BoyaBlindGrasp>。本文件替代之前累积的交接说明；
`docs/status.md` 为当前状态摘要，带日期的实验文档和 JSON 为历史证据。

## 目标与当前结论

**2026-10-26 最新：按用户成本/收益要求，提前失败复位改为可选，默认恢复原时限。**
`configs/verified_support.toml`已逐字节恢复原时限配置，与legacy文件和原大规模启动TOML相同。
`failure_reset_candidate.toml`保留提前结束功能，未删除验收证据，不启用新的长预算任务。
16世界47.71s那次为正常超时复位，掉落/不可达计数均0，不能称为新增功能的额外成本。
当前没有学习效果或同等墙钟收益对照，不能因功能验收通过就默认采用；未来需证明单位墙钟
有效采样或独立抓取表现改善才考虑启用。普通回合末复位/严格落稳保留，桌内可恢复扰动仍继续。
原GPU0基线已按4小时工程预算结束：62更新、8126464交互、65536回合、累计成功1；
这不是收敛结果。优先核查真实策略的engage/score/抓持，而非优化可选辅助。
决策和身份核对见`references/failure_reset_default_decision_2026-10-26.json`。

**2026-10-26 前一阶段曾采用：掉落/确认范围外后结束，环境辅助开始新回合。**
以下为此前验收记录，当前默认以上一段为准。
恢复配置`configs/verified_support.toml`新增`failure_end_mode="failure_reset_v1"`；
原时限配置逐字节保存为`configs/verified_support_time_limit_legacy.toml`，SHA仍58144873…。
对象触地或整个包围球低于桌面、或超过约1.759m机器人接触外包范围加对象半径，
连续两个84ms边界确认后terminated；只过桌边或掌心跟踪误差大不会直接结束。
PPO/DAgger记录原失败，普通部分复位并清空该世界GRU/H=5历史；学生160维输入与奖励不改。
新旧规则有指纹/检查点保护；旧模式metadata/快照布局保留。不可达判据是保守外包，
范围内的IK/障碍不可达尚不能证明；桌内退让与手策略配合仍未完成Warp验收。
CPU237/237；4096世界1366掉落/1365不可达结束并复位，1365正常世界无误判且状态保留；
各条件覆盖全部237变体。完整CPU/CUDA219 passed/16已有告警，最终专项30 passed/1 skipped。
16世界新模式4更新/2048交互/16回合运行检查结束、成功0；共享负载下末次复位47.71s。
旧GPU0大规模基线保留原协议，未热更，新模式暂无长预算训练进程。
冻结第56更新教师的三对象名义尺度1.0独立30秒诊断为0/12，抬升切换均0；
尚不能把“无切换”直接归因score实现。学习/臂手恢复配合与复位开销仍是重点。
见`docs/failure_reset_2026-10-26.md`及同名references审计；以下为此前阶段记录。

**2026-10-26 本轮：先验收可包覆/局部抓持，盘子保留困难测试。**
修复旧CPU抓姿工具只查首个凸块的遗漏，新增全部活动凸块/桌面/自碰撞/8轴IK诊断。
独立脚本同状态、同对象专用手指动作，仅改掌心目标：糖盒和正放杯两分支都抬起约13cm、
连续保持3秒以上；苹果和倒扣小杯均未稳定抓住，适配未增加本轮成功对象数。
这些手指目标来自几何拟合，不是学成策略或学生训练标签，PCA在该脚本诊断中明确关闭。
新增CPU退让原型：先竖直抬离、重新横向对准、再接近，杯组/正放杯的额外追推
约68/93mm消失，接近误差约0.9mm；只测张手/PCA，不等于恢复抓持。
强扰动后的苹果仍滚出桌面，逐子步无机器人—对象接触，分支差异尚未归因，不推广全对象。
CPU全量163 passed/49 skipped，最终新功能/旧入口6 passed，Ruff通过。
生产CPU/Warp任务、配置、奖励/学习和学生输入未改；退让未接入Warp，训练仍保留全部237变体。
原文写完整YCB，未写只训练可包覆对象；按用户意见调整的是本轮验证优先级。
视频、原始数值和边界见`docs/grasp_recovery_2026-10-26.md`及同名references。

**2026-10-26 用户问题核查：已实现独立臂重新接近对照，未替换正在训练的基线。**
论文训练明确使用静态物体估计；当前固定初始目标因此不会追随被推走的物体。
可选`configs/tracked_reach_candidate.toml`在策略边界用当前对象中心更新臂目标，
学生仍为160维本体输入；它是理想外部感知对照，不是论文原训练条件。
同一状态、同一次推动的苹果/杯组/盘子，实际掌心目标误差由121–553mm降至0.9–9.1mm；
不是抓取成功测试，杯组追踪分支反而多推远约68mm，不能称整体抓取已修好。
视频红色倒扣物为029_plate×1.2。237变体名义张手目标均无手/桌相交；
这不证明倒扣、大尺寸和固定姿态下均可抓取，仍需Boya抓边/接近空间验证。
79型号×0.8/1/1.2是本地分布；论文78是表II评估数，不能声称精确训练清单/尺度对齐。
CPU158 passed/49 skipped；新模式当前0.5ms离散CUDA真实步5 passed；
默认四模式CPU/GPU专项4 passed。默认模式metadata保持原样，跨臂模式checkpoint拒绝混用。
见`docs/grasp_setup_and_reacquisition_2026-10-26.md`及同名references审计。

**2026-10-26 当前运行：训练网页已接入，GPU0大规模教师已启动。**
`runs/warp_teacher_monitored_gpu0_20261026_v1/`，训练PID3959809；
全79对象/237变体/4096世界、扩大Position rank6、beta=0.5，
`configs/verified_support.toml`数值与前次0.5ms整批验收配置逐项相同。
本次工程预算2000更新或4小时，先到为止，不称作者公开训练预算。
已完成至少22次PPO更新，2949120交互/24576回合/成功0；后续以该目录status.json/metrics.jsonl为准。
网页PID3959812，服务器本机http://127.0.0.1:8766/，远程需转发8766。
首段及每25更新从真实训练录约10s/最多4世界/24fps，最近8段保留；支持网页请求录制。
只拷贝实测状态，独立进程渲染，无另跑物理或改动作；跨复位保存实际变体并直接切换。
首段四视图10.08s/436992字节已生成并验证实际播放/拖动/下载，刷新不打断；
网页请求的手动录像已实际生成并确认对象索引，未改物理状态。
曲线区分训练成功率与独立30s评估；接触重叠仅计奖边界代理距离，不是全子步CAD上界。
新功能/四模式快照相关专项最终11 passed；浏览器桌面/手机、曲线、CSV和MP4跳转通过。
全量support_v1回归为200 passed/1旧bounded快照精度失败，qvel差3.171e-5超过2e-5；
其后独立四模式复核通过，旧阈值/物理/奖励/学习核心未改，不宣称全量一次全绿。
详细说明`docs/training_dashboard_2026-10-26.md`，审计`references/training_dashboard_2026-10-26.json`。
仍无收敛策略、独立评估性能或真机结果；下方“无长预算训练”是此前阶段状态。

**2026-10-26 本轮已采用：恢复训练配置改为0.5ms物理步长与匹配的离散接触响应。**
`docs/contact_onset_repair_2026-10-26.md`记录新锅0.8/world615的315ms固定输入窗口：
5ms→1ms正常接触后，CPU原CAD最大采样穿入2.192→0.132mm、Warp1.513→0.155mm；
条件表面覆盖上界分别0.632/0.655mm。没有修改指令/驱动/惯量/限位/原CAD。
1ms候选已完成237/237 CPU reset及全4096世界/4更新/4096回合；计奖手物3.625mm、
被接受3.396mm，>5mm为0，但独立补录确认锅/锅盖/垒球仍约2mm真实穿入，未采用。
最终`configs/verified_support.toml`采用0.5ms物理/168子步/84ms策略周期、
`normal_contact_profile="discrete_resolved_v1"`、newell_v1与已有CoACD分块；
旧1ms/原凸包配置原文保留为`configs/verified_support_discrete_1ms_legacy.toml`。
CPU237/237；GPU0全237变体/4096世界/4更新/524288交互/4096回合及末次复位通过，成功0。
计奖边界物桌0.764mm、手桌0.612mm、手物0.850mm、被接受0.817mm、自接触1.789mm；
无>1mm手物计奖接触。逐子步腕角越限0°、mimic0.001224rad、腕速19.594rad/s。
原锅同输入窗口0.5ms时原CAD采样穿入0、条件上界0.5mm；实际训练锅557的完整9.996s
逐0.5ms CPU几何复核代理峰值1.308mm（累计>1mm 5.5ms，最长1ms），最深事件附近641帧
原CAD未检出穿入、条件上界0.5mm。汤罐同轨迹代理峰值0.747mm。
全世界子步接触上界未提供；上述整批接触峰值是计奖边界，不宣称任意动作全程零穿透。
最终CPU/CUDA195 passed、11条已有转换告警，Ruff通过。全部本轮进程已结束，无长预算训练。
新接触模式`discrete_resolved_v1`仅允许discrete，tau=实际dt，具有指纹与跨dt拒载。
这是重建物理适配，不是论文原参数或硬件标定；未得到学会抓取的策略。以下为此前阶段证据。

**2026-10-26 最新：剩余真实穿透已留存；有接触柔度候选改善，但仍未整体修复。**
新增compact接触状态留存和原CAD/载荷检查。锅原CAD与FF末节均闭合，同触点在两者内部；
九孔板原顶点低于桌面8.611mm。三角绕序修正、关闭MULTICCD、官方diagexact均未统一消除，
这些诊断分支未写入训练；Warp不支持diagexact，IPC不是本刚体任务的免穿透开关。
独立 `configs/reference_normal_candidate.toml` 使用 `normal_contact_profile="reference_rigid_v1"`：
DexGraspBench手部正常接触solref5ms/solimp[:3]=[0.5,0.99,0.0001]应用于活动刚体碰撞体，
这是明确重建适配，未声称硬件标定。1ms步长、摩擦、PD/惯量/力矩/限位/MULTICCD等不变。
旧支撑目录233/237通过；新目录用真实动力学重新准备，独立CPU237/237通过原5s/2s窗口。
GPU1全部237变体/4096世界/4更新/524288交互/4096回合及末次复位通过，成功0。
本候选物桌边界峰值3.242mm、手物/被接受6.088mm；>5mm得分13世界16时点→本次2世界2时点，
两条PPO不同轨迹，不能当同动作因果比较。腕角越限0°、mimic0.000968rad、腕速18.100rad/s。
锅1.0/world557/boundary31的原CAD密集采样仍有3.629/4.208mm双向表面穿入，**未替换默认或启长预算**。
第二条汤罐1.2/world2004/boundary118=5.083mm，仅有事件数组，本轮未保留其完整状态；
观察器已补齐全部深得分事件的留存逻辑，但新逻辑尚未整批复跑。优先实际载荷/相对速度/碰撞近似。
新模式有指纹及checkpoint拒载，缺字段geom_defaults；CPU147 passed、43 skipped，新CPU/CUDA专项3 passed，Ruff通过。
详见 `docs/remaining_contact_load_2026-10-26.md` 及同名审计；全部诊断/候选进程已结束。

**2026-10-26 最新：已实装凸面法向修复；局部厘米级异常已消除，整批穿透仍未验收。**
MuJoCo #3691 / proposed PR #3692：前三轮廓点近共线，木块一面法向错约89.0366°。
新增 `simulation.mesh_polygon_normal_mode="newell_v1"`，模型上传前完整非三角轮廓重算法向，
保留三角编译法向、MULTICCD、全部顶点/拓扑/原质量惯量/接触及执行器参数，依赖只读。
同原木块快照只改一个面的法向：CPU34.079→0.140919mm、Warp→0.140888mm；
同初值/同ctrl续积分0.5s，该碰撞对峰值34.079→0.592332mm。不能当作无手静置或抓取成功。
独立候选 `configs/newell_convex_candidate.toml`，缺字段仍compiled，已加指纹及checkpoint拒载。
CPU原门槛237/237落稳；GPU1全237变体/4096世界/4更新/524288交互/4096完整回合，
初始及末次复位通过、成功0；逐子步腕角越限0°、mimic0.00104296rad、腕速14.48314rad/s。
但计奖边界手物仍11.263mm、被接受7.919mm、物桌12.879mm；未替换verified_support默认。
全新轨迹木块原时点2.362mm；跨PPO运行不是同动作因果对照。新的最深手物为world43/boundary93，
被接受峰值为汤罐1.2/world2004/boundary119，优先冻结原CAD/三角轮廓/载荷；不以奖励过滤代替修物理。
CPU144＋CUDA42个唯一测试最终分别通过，Ruff通过；CUDA11条已有转换告警，曾修正新增测试的模式冲突。
79/79原网格哈希未变；当前无长预算进程。详见 `docs/polygon_normal_repair_2026-10-26.md`。

**2026-10-26 最新：木块厘米级接触已定位到多点接触生成路径；已有单状态候选，未改默认。**
实际4096世界首32步保存完整快照，world3143/070-a木块/2.688s再次出现约34.079 mm记录。
同姿态CPU/Warp均约34.079 mm；诊断关闭MULTICCD后分别为0.140217/0.140186 mm，零积分。
单物体编译、改mesh惯量编译方式均未消除；重新提取两个原网格且世界顶点误差<8.5e-10m时，
默认接触也回到约0.14mm。因此应查网格凸面特征及多点流形生成，不能直接认定CAD穿透34mm。
MULTICCD关闭只作诊断，不写入默认；仍需全部237变体支撑和真实带载验收。
DexGraspBench多凸块/接触配置、ManiSkill视觉/碰撞分离已按本地固定源码核对，
本轮网络复核连接被重置并记录。没有修改原数据、生产物理或奖励，也没有新增完整回合。
见 `docs/contact_generation_reference_2026-10-26.md` 和同名references审计；以下为此前记录。

**2026-10-25 最新：从动积分修复已采用；物理穿透仍未解决，原数据未改。**
当前恢复配置 `configs/verified_support.toml` 已启用 `integrator="discrete"` 与
`mimic_constraint_mode="rigid_ratio_v1"`；原reproduction.toml保持历史模式。
真实故障快照中原约束与隐式阻尼更新的有效惯量相差112.69倍，官方discrete联合求解后
forward与实际相对加速度一致。原物理步长1ms、PD/阻尼/惯量/力矩/限位和4个被动坐标均保留。
全79对象/237变体/4096世界、4更新/524288交互/4096完整回合，成功0；
逐子步最大mimic=0.00088704 rad、腕角越限0°、腕速18.26878 rad/s；全部进程已结束。
该默认仍有被接受5.782 mm手物深接触，不能称物理穿透已解决。
派生分块碰撞在 `configs/convex_mimic_candidate.toml` 独立试验：237/237准备姿态、
GPU4096世界完整回合通过；约束容量512溢出，补2048后重跑无告警，mimic=0.00098038 rad、
腕角越限0°。但边界手/物深度32.648 mm、被接受8.050 mm，未替换默认。
后续应保存木块070-a/world3143/boundary31的完整接触状态，核查真实几何和载荷。
原始79网格哈希未变、237变体顶点与原质量/惯量/质心参数逐项一致；共享数据只读。
完整CPU/CUDA181 passed/17条已有告警，补充原CAD查询1 passed；Ruff通过。
失败的共同坐标阻尼与全接触高阻抗方案已移出生产代码，不重新采用或盲扫这些参数。
新模式进入metadata/fingerprint/checkpoint校验，缺字段按历史implicitfast/urdf_soft_v1重放。
详情优先读 `docs/discrete_contact_repair_2026-10-25.md` 和同名references审计；以下为先前阶段记录。

**2026-10-25 双侧真实表面覆盖判定已接入生产CPU/Warp，并完成验收。**
恢复配置 `configs/verified_support.toml`新增 `coverage_contact_mode="dual_surface_witness_v1"`：
从接触中点恢复双方表面点，同时检查原CAD距离/法向及掌侧方向；沿用2 mm/0.5容差，
没有新增穿透深度截断。对象网格查询按每世界当前geom_dataid选择，支持全部237变体。
原GPU完整4096世界快照旧标志逐项复现；杯子world3942覆盖CPU/GPU均1→0，
同接触全批接受连杆127→103，物理状态/任务RNG和教师any-contact标志未改。
新模式进入metadata/fingerprint及checkpoint拒载检查；缺字段按hand_midpoint_v1历史重放。
原reproduction.toml仍保留旧模式。物理/控制参数未改，不能据此称穿透和mimic已修复。
完整CPU/CUDA support_v1回归167 passed、10条已有告警、142.04 s；Ruff通过。
GPU0新规则4更新、524288交互、4096完整回合，237变体均有回合，成功0；PID2357959已结束。
所有逐世界原GPU接触/奖励核对通过；腕角越限0°，腕速峰值22.12311 rad/s、mimic0.388676 rad。
新轨迹仍有最大13.826 mm的接触得分；>5 mm为70世界/109计奖时点，覆盖占比1.442%。
不是同动作对照，不能与旧轨迹比例直接比较优劣，后续继续碰撞分解和载荷响应修复。
见 `docs/dual_surface_coverage_fix_2026-10-25.md`、同名references及
`runs/dual_surface_ppo_gpu0_20261025_212718/`。没有长预算训练或有效学习抓取结果。

**2026-10-25 修复依据与固定异常状态已补齐，尚未实施生产修复。**
核对原论文/GraspXL/DexGraspBench/NVIDIA指南；原论文无明确穿透惩罚，代码仍Coming Soon。
4096世界/3更新/393216交互中，手侧中点改表面点的只读候选未消除原>5 mm有效接触，未采用。
深接触完整快照 `runs/surface_candidate_gpu0_20261025_202721/surface_peak_snapshot.npz`，
world3942/065-j_cups/4.452 s：CPU/GPU手物最大重叠均约18.907 mm，非此例Warp独有误报。
得分接触的对象侧点离真实杯CAD 3.588–4.852 mm；当前只查手侧，固定样本补查双方表面后
覆盖1→0。每对象一个凸包并非凸分解；优先参考DexGraspBench多凸分块及双方真实表面检查。
这是固定样本候选，生产reward/物理未改，凸分解及mimic载荷响应尚未修好。
本次进程2256890已结束，未完成回合，不报告成功率；Ruff通过。详情、限制、来源与哈希见
`docs/contact_repair_basis_2026-10-25.md` 和同名references JSON。

**2026-10-25 已补原GPU接触/奖励对齐，前两项仍未修复。**
新增只读BoundaryRewardAudit，逐世界记录实际计奖边界的接触深度、通过CAD过滤的
接触最大/最小深度和原reward分项，接受标志每步均核对原inner，未改任务或物理。
GPU0同恢复配置4096世界、4更新、524288交互、4096完整回合，成功0，进程2218868已结束。
全部524288个世界×计奖时点核对通过；被接受接触最大15.918 mm，实例为魔方1.2/world912。
>5 mm得分接触发生于6世界/15时点，仅靠这些接触得到的覆盖占总覆盖奖励0.159%；
>2 mm占14.819%，分档仅描述，不直接添加训练截断。尚不能称策略已学会利用它。
持续mimic偏差与较深接触仍未修复，不能由本轮跑通视为验收通过。
运行 `runs/reward_contact_gpu0_20261025_200256/`；详情和审计见
`docs/reward_contact_audit_2026-10-25.md` 及同名references。Ruff通过，CUDA专项4 passed。

**2026-10-25 已量化demo接触问题，并修正仅影响离线展示的网格缓存错误。**
四个保存世界中，任一mimic误差>0.05 rad累计1.903–2.761 s，最长连续0.236–1.282 s；
不是全为瞬时尖峰。这些是描述分档，不是新训练门槛。
保存Warp姿态上的CPU几何重算：手/物最大重叠6.39–12.38 mm；糖盒/桌面最大19.40 mm，
>5 mm连续96 ms；机翼/桌面仍为2.825 mm。不是原GPU接触力或逐世界reward重放。
原录制器没有保存逐世界GPU奖励分项和接触深度对齐，尚不能断言异常接触是否被奖励。
四视图渲染原先切换mesh未清除CPU的geom_sameframe快路径，部分物体显示朝向错误；
现用显式geom变换重出 `training_demo_corrected.mp4`，原GPU训练轨迹未改。
CPU生产reset已有mj_setConst，Warp运动学本就显式组合geom位姿；本次不改任务或物理。
新增解析几何回归1 passed；旧离线审计v1的接触数值已标无效，v2与独立机翼最低点峰值一致。
见 `docs/training_contact_audit_2026-10-25.md` 与同名references；长预算前重点是耦合持续性、
接触几何和真实奖励对应关系，不要求零穿透或脚本先抓成功，不继续盲扫接触/惯量参数。

**2026-10-25 GPU0新恢复配置已跑完短程教师PPO并录制demo。**
全部79型号/237变体、4096世界，扩大Position rank6、beta=0.5，4次更新、524288交互、
4096完整回合且237变体均有回合，成功0；进程2089027已结束，未启动长预算训练。
运行目录 `runs/verified_support_ppo_demo_gpu0_20261025_184412/`，含checkpoint与实测轨迹。
逐子步腕角越限最大0°，全批腕速峰值21.23994 rad/s、mimic最大0.376965 rad，仍需监测。
训练前选定糖盒/苹果/杯子/飞机B各1.0尺度一世界，保存10.08 s逐毫秒状态并生成原速四视图。
物体保留原训练速度扰动，橙色提示对应扰动；不是纯静置实验或学会抓取的结果。
`train_full_ycb.py`新增 `--config`，录制仅复制状态，不改动作/任务/物理参数。
学习链路专项11 passed，Ruff通过；核心物理语义未改，不重跑已通过159项完整回归。
见 `docs/training_demo_2026-10-25.md` 与同名references审计。

**2026-10-25 已恢复全对象静置：新增独立配置 `configs/verified_support.toml`。**
已定位旧reset仅按网格坐标朝向贴桌、未保证支撑平衡；瓶子会先大幅倾倒。
仅等20 s仍有79/4096未过，统一几何稳定面启发式也有60/4096未过，失败均保留。
最终从真实连续落稳轨迹生成79型号×3尺度/237变体的网格哈希、质心坐标系绑定姿态清单，
接入CPU/Warp的 `task.spawn_orientation="verified_support_pose_v1"`，保留随机yaw。
新配置选择support_v1，仍连续2 s在0.5 mm/0.5°内、最多5 s；不改写实测速度或筛对象。
正式CPU237/237、Warp seed0 4096/4096通过；seed1另4096/4096复位通过，随后自然静置5 s
全部在0.5 mm/0.5°内，最大0.254063 mm/0.319494°，全程无手接触。
首个84 ms控制步8世界通过；完整CPU/CUDA159 passed、12条已有告警；未正式训练。
新模式/姿态清单进入metadata/fingerprint和checkpoint检查，历史缺字段按mesh_frame重放。
原 `configs/reproduction.toml` 仍是旧mesh_frame/legacy；必须显式指定恢复配置才使用新路径。
这是重建环境的初始朝向适配：每变体一个验证姿态＋随机yaw，取代随机roll/pitch，
不等于作者未公开的原reset分布；GraspXL需另建独立姿态清单。47个旧零约束力子步等数值
分叉未唯一定位，不能称所有接触问题已修。见 `docs/object_rest_recovery_2026-10-25.md`
与同名references JSON。当前无需为初始化问题剔除原9个型号或从其他数据集凑数。

**2026-10-25 按用户要求，默认落稳验收改为连续位姿窗口，并完成匹配箱体桌面的Isaac对照。**
`task.settle_mode="pose_window_v1"`：相对固定窗口起点≤0.5 mm/0.5°连续2 s，每1 ms检查；
超标重开窗口，最多等5 s。实测速度保留但不作此模式门槛；原stationary_v1/fixed兼容重放，
新旧验收checkpoint拒绝静默混用。未清零速度、锁物体或筛对象；全批失败仍拒绝启动。
旧完整轨迹离线重算：legacy 2202/4096通过，support_v1 3948/4096通过；
新模式实际support_v1全237变体/4096世界重跑3942通过、154未过，未训练。碰撞内核默认仍legacy。
真实糖盒/杯子等待2.05/2.00 s后已进入首个84 ms控制步，这不是抓取成功。
同五个故障初态统一位姿口径：MuJoCo CPU 4/5、Warp候选1/5、Isaac GPU 3/5；加方块后Isaac4/6。
Isaac匹配箱体桌面、1 ms、9.81、摩擦0.5、原质量惯量/初态且禁休眠；两个瓶子末1 s仍移动4.25/4.65 mm。
源资产相同但PhysX烹饪误差仍约0.07 mm，支持力读回有倍增；不能称严格同碰撞或唯一根因。
不把持续漂移说成通用毛病，也不据静置迁移整套项目。继续CPU抓取基线，Isaac留作对照。
用户本轮授权以位姿稳定替代速度守卫；下方带日期的“守卫不改”是此前阶段的历史约定。
完整CPU/CUDA回归148 passed；计数修正后reset/trace专项36 passed，保留已有Warp告警；Ruff通过。
见 `docs/pose_settling_backend_comparison_2026-10-25.md` 与同名references JSON。

**2026-10-25 已补测CanonDex自身DGN原生物体，不再只比较导入的YCB。**
瓶子/罐子/手机3型号、原配置0.06尺度、全部20个源桌面姿态，CPU各12 s全部记录。
手机默认姿态首秒自行倒下：约66.16 mm/89.87°，随后稳定；原仓库旧轨迹也显示约66.37 mm/90.08°倒下。
20项最后1 s最大位移约0.004948 mm、最大转角0.013798°，均有地面接触且无机器人接触。
原生位姿窗口20/20、位姿＋速度窗口18/20；仅比较本项目前5 s速度条件为14/20，不能等同完整reset成功率。
GPU只完整测得瓶子两姿态，均微动；额外GPU扩样已主动中止，不算全量GPU验收，所有进程已退出。
六次自由落体校准约10 m/s²；保留原生资产/姿态/质量/摩擦/休眠，仅绑定已有数据目录。
三次初始化适配失败与在途GPU成本均保留，精确总物理步未知。CanonDex只读，生产默认/守卫未改，没有训练。
不能再以“原生物体全部不动”为前提，也不能把速度窗口失败直接当成明显漂移；本项目Warp剩余问题仍未修复。
见 `docs/canondex_native_rest_2026-10-25.md` 与同名references JSON。

**2026-10-25 已把本项目故障物体实际放入CanonDex完整UR16e＋Boya的PhysX场景。**
保留清洁剂瓶三初态、糖盒、积木的质量／惯量／旋转，另加方块；原生GPU默认导入和
精细分块禁休眠均6/6通过原速度窗口，后者最后1 s最大位移约0.003721 mm。
CPU精细禁休眠最大约0.100381 mm，但四个瓶／糖盒仍未过速度窗口。12例自由落体校准
实测约10 m/s²，无手接触、测量中不写物体状态。不能再把这些资产称为必然无法放稳。
默认烹饪表面误差0.919 mm，精细分块约0.07 mm且接触表示变了，不能称严格同形状或定位唯一根因。
GPU支持力读回有倍增，与自由落体校准不一致；尚未区分报告／质量缩放／求解贡献。
最初导入器USD初态重叠导致容量异常，已修正并保留失败；该异常不归为资产／引擎故障。
CanonDex本轮只读，其他任务在更新其文档；所用核心源哈希一致。生产默认／守卫未改，没有训练。
见 `docs/canondex_object_support_2026-10-25.md` 和同名references JSON。

**2026-10-24 补充单项证据：DexGraspBench在3.16下的稳定性不依赖noslip。**
五官方物体/全部38桌面姿态，noslip=2与0各5 s共76条独立CPU轨迹：最大末段位移
0.121737/0.121677 mm，原速度窗口均26/38，全部末段有接触；原生分支精确复现旧指标。
不能把缺少noslip、随机倾角或厚桌面任一项直接当成剩余漂移的已确定根因。
原生稳定支撑的差异尚未逐项归因；生产模型/门槛未改。见
`docs/dexgraspbench_noslip_2026-10-24.md` 与同名references JSON。

**2026-10-24 补充：DexGraspBench桌面评估确有plane支撑，关闭全局重力不等于悬浮。**
它对物体施加向下`10*obj_mass`的等效重力，使用多凸块和CPU noslip=2。
按用户要求新增无支撑与同高度plane诊断：CPU/Warp各5个无支撑样本均按重力在0.1 s下降
约49.5405 mm；plane下CPU/Warp各只有1/5达到原速度窗口，CPU也有毫米级末段运动。
只换平面不等于完整原生协议，也没有普遍解决静置。默认模型/重力/门槛未改，没有训练。
见 `docs/dexgraspbench_plane_comparison_2026-10-24.md` 和同名references JSON。

**2026-10-24 最新静置核查：六个官方环境36文件，新增CPU/Warp独立支撑实验。**
robosuite、MetaWorld、Fetch、Playground的物体/桌面片段各4朝向：CPU16/16达到原速度窗口，
Warp15/16；唯一未过片段末段约0.327 mm竖直振动。这不是四个完整机器人环境的验收。
ManiSkill设置PhysX休眠门槛并用预处理多凸块；本轮资产包完整哈希与官方声明一致。
同款清洁剂瓶六凸块移植到本机MuJoCo后也不保证Warp严格静止，不能称换资产已修复。
原记录初态的单因素诊断发现支撑箱体厚度敏感：保持顶面/xy/物体/质量惯量/接触参数，
仅由总厚0.6 m改为0.05 m，support_v1下world863末段5.845→0.0037 mm，358为8.464→0；
但3199反而4.303→8.467 mm，糖盒/积木也未全部通过。CPU两种厚度基本一致。
这是碰撞/支撑计算数值敏感的证据，尚未定位具体环节，不是整体修复；默认桌面、
物理参数、休眠状态和严格守卫均未改，没有训练。完整结果/来源见
`docs/tabletop_environment_review_2026-10-24.md` 与同名references JSON。

**2026-10-24 按用户要求，后续主线转为参考 DexGraspBench 的 CPU 抓取基线。**
已执行固定上游提交的 Shadow 六方向承力样例5/5通过，以及 UR10e＋Shadow 桌面样例5/5通过
原生终点判据和另加的2 s保持。这些是官方已收集成功样例的正对照，不是未筛选成功率。
已新增独立 UR16e＋Boya CPU 几何规划/分阶段执行基线，四对象×三尺度12例中3例实际抬升
至少10 cm并连续保持至少2 s：糖盒0.8、杯子1.0/1.2，最长有效保持3.446–3.566 s。
杯子1.0用最终简化代码独立复跑，结果一致；原速视频已保存。其余9例保留为失败。
这是使用物体几何的工程基线，不是已训练盲抓策略，也没有运行 BODex 原始优化器。
默认物理/训练配置、两活动腕和严格训练reset守卫均未改；基线用独立固定1 s预热，
另报原速度窗口（本次12例均达到），不据此启动原4096-world训练。
入口 `scripts/run_cpu_grasp_baseline.py --plan`、`configs/cpu_grasp_baseline.json`，
方法、边界、全部结果和视频见 `docs/cpu_grasp_baseline_2026-10-24.md` 及同名references JSON。
优先完善这条可重复抓取对照；Warp剩余问题保留为独立支线，不再独占主线。

**2026-10-24 已对修复候选补4096-world逐毫秒轨迹及CPU复核。** 同名义配置本次1474个严格失败，
其中1241个最后1 s在0.1 mm/0.1°内，1447个在1 mm/1°内；这些分档仅描述，不改守卫。
最后1 s全4096世界均有桌面接触，但25世界的47个子步物体广义约束力全零，
CPU同状态冷启动forward均有非零力；尚未复制Warp缓存/求解中间状态，不能直接认定新GJK漏检。
三个清洁剂瓶1.2最后1 s漂移6–8 mm，完整CPU从相同原始状态可落稳；前段分叉原因待查。
该独立支线后续可重放上述47状态、核对约束激活/法向/求解，再追world863前0.6–0.9 s差异扩大过程；
不要把1474个失败全称明显滑动，也不能把剩余全部宣称正常。默认legacy、门槛/物理参数均未改。
见 `docs/remaining_reset_support_2026-10-24.md` 和同名references JSON。

**2026-10-24 已补DexGraspBench原生对象静置对照。** 五官方对象、38官方桌面姿态，
省略机器人、执行原物体加载/复位/外力代码，在CPU MuJoCo3.3.2及3.16各运行5 s。
默认空中样例在无重力/地面/外力下全部严格不动；桌面原生1 N承重在3.16下最后1 s
最大位移0.1217 mm、转角0.0781°，38种姿态均未丢接触，但12/38仍过不了本项目连续速度窗口。
因此不能将“守卫失败”直接称为明显漂移；该门槛不是DexGraspBench原生验收。
未运行完整抓取基准，未改本项目门槛/模型/默认碰撞模式。见
`docs/dexgraspbench_rest_2026-10-24.md`及同名references JSON。

独立复现 **See to Reach, Feel to Grasp: Learning A Blind Grasp Reflex for Anthropomorphic
Robotic Hands**（arXiv:2609.31323v1），只替换为 **UR16e＋Boya V3.2 右手**及必要适配。
目标是尽量保留原论文的桌面、对象、任务和分布。尚未取得作者原始 MJCF/训练代码及完整参数；
当前是明确标注的重建环境，`original_paper_environment=false`，不能称原环境完整复现。

**2026-10-24 接触修复候选已接入，默认仍legacy，全规模静止未解决。**
`simulation.warp_collision_kernel="support_v1"`对齐CPU选面，离散box/mesh采用一致的float64
支撑/GJK几何计算，保留原物理参数与阈值，安装包只读。原168个漏检帧恢复接触、168个分离
对照零虚假接触，六型号连续1 s无接触丢失。4096-world严格验收仍1455个未通过（2641曾通过），
整批拒绝开始，不启动训练。不能断言剩余都是真实滚动。新模式有独立metadata/fingerprint，
旧checkpoint不能静默混入；同进程不能混用内核版本，历史重放使用独立进程。
新模式完整CPU/CUDA回归135 passed/10条已有告警，legacy reset/重放专项26 passed/2条告警，
Ruff通过。单元和局部修复不替代前述全量验收失败。
优先看 `docs/object_contact_fix_2026-10-24.md`，前轮原因诊断继续保留。

**2026-10-24 支撑接触诊断：已找到Warp/CPU选面差异，默认环境未修复。**
本机Warp `_aligned_faces`返回首个满足约5.1°容差的面，官方CPU3.16选择最平行候选。
独立原箱体桌面＋单物体，积木/泡沫砖/布丁盒1 s漂移为22.03/8.67/8.36 mm；
只在诊断进程对齐该函数、保留原阈值和物理参数后降到0.887/0.666/0.489 mm，接近CPU。
另确认四型号12个冻结状态的支撑漏检在GJK阶段：广相有碰撞对，GJK返回小正距离而不进EPA，
接触和支持力为0；CPU同状态仍有接触。未修改安装包、默认桌面、接触或静止门槛，
尚无新4096-world通过结果。优先看 `docs/object_support_cause_2026-10-24.md` 及同名审计JSON。

**2026-10-23 最新：初始张手流程确认正常，先验/engage/score 逻辑未改。**
已修对象库仅首个网格编译碰撞凸包的问题：新默认 `objects.collision_mesh_compilation=
"all_convex_hulls_v1"`，237/237 网格有图/多边形，保留旧物体惯量、质量和坐标定义。
新增 `task.settle_mode="stationary_v1"`：连续 0.2 s 线速≤0.002 m/s、角速≤0.02 rad/s，
且仍在桌面范围，才接受回合；最长等待 5 s，不改写速度，不筛除对象。
按用户要求新增 `task.spawn_clearance=0.0`，最低点直接贴桌、初始速度为零；历史缺字段仍用1 mm。
**当前4096-world静止守卫仍未通过：同配置两次3475、3483个未通过，整批已拒绝启动。**
最新5 s逐毫秒静置记录无机器人—对象接触。最后1 s有2898/4096在1 mm/1°内，
位移>5 mm为249个世界、8个型号；严格未通过者中2287个仍在1 mm/1°内。
“守卫失败”不能等同于明显滑动；窗口阈值仅描述，守卫未改。
见 `docs/initial_object_motion_2026-10-23.md` 及同名 references JSON。
前版1 mm为3480个失败；取消初始倾角诊断为3473个；仅把桌面摩擦0.5加到1.0为3485个。
后两项均为诊断覆盖，默认倾角和摩擦不改。飞机有近乎纯竖直残余速度的失败样本，
不能把全部运动归因于轮子滑动；该模型的轮子无独立关节。见 `docs/direct_placement_2026-10-23.md`。
五个开源项目16个源文件的固定提交/哈希核查见 `docs/reset_reference_review_2026-10-23.md`。
目标论文reset未公开；当前连续速度守卫不是论文官方门槛，也不等于所有失败都在明显滑走。
后续优先核对支撑碰撞资产及无手接触时的位移/转角/支持力，不继续盲扫摩擦。
新默认尚不具备长预算训练的验收结论。原腕速录像和四更新来自旧碰撞编译，仅为历史证据。
历史配置仍保持旧编译/等待及完全一致的 metadata/fingerprint；新模式拒载旧碰撞 checkpoint。
见 `docs/reset_stability_2026-10-23.md` 和同名 references JSON。不要将这项对象稳定性问题
重新归因到初始握拳或重定向；张手目标经 PCA 后四指屈曲最大约7.2°，不是握拳。

已接通多对象 CPU/Warp 任务、recurrent PPO 教师、在线 DAgger 学生、重定向与 PCA 工具。
**2026-10-23 已修正掌心指令积累与限位起效区的目标错配，当前默认 `task.palm_ik_reference="command_margin"`。**
在独立指令配置中计算并积分 8 轴 DLS，实际关节仍由原 PD/速度前馈跟踪。
腕部目标留出现有 2° 数值 margin：FAJ3 指令约 ±13°、FAJ1 约 −13°～38°；
物理硬件范围、限位参数、0.5° 故障容差、物理步长/接触/增益/惯量均未改，也不剪实际状态。
未带指令余量的 command 分支虽跑完大批量，却有约 2° 自由姿态误差，未采用为默认。
新默认自由接近约 0.815 mm / 0.023°，同糖盒脚本 UR 误差由 0.515 降到 0.043 rad、
腕速由 15.75 降到 5.84 rad/s，物体最高升高约 73 mm；仍无保持/成功，不能当成学会抓取。

新默认在 GPU 0、79 对象×3 尺度/237 变体、4096 worlds、扩大 Position rank6、beta=0.5
从 reset 跑完 4 次 PPO 更新、524288 transitions、4096 完整回合；逐物理步腕角越限最大 0°，
成功 0。目录 `runs/palm_command_margin_full_ycb_4096_20261023_131956/`，PID 3543836 已结束。
这是有预算上限的控制验收，当前没有长预算训练进程。实际腕速峰值仍 21.39 rad/s、
mimic 峰值 0.313 rad，手部接触/耦合和硬件响应未完整验收。
21.39 原事件仅有聚合日志，没有视频或峰值世界索引。同配置 4096-world 补录得到
玩具飞机 1.2/world 369/FAJ3 在 3.493 s 的 19.75 rad/s，已保存逐毫秒轨迹和原速/慢放。
峰值瞬间接触力矩为 0，前段有接触负载，随后回摆并由限位反弹；最长连续超 3.14 为 35 ms。
单次实际速度尖峰不单独阻断 PPO；论文限制生成指令，Boya 的 3.14 不是论文逐子步验收线。
持续振荡、穿透及奖励可靠性仍监测。证据见 `docs/wrist_peak_video_2026-10-23.md`。
实现与开源依据见 `docs/palm_command_candidate_2026-10-23.md`，审计同名 JSON 在 references。
默认变更有检查点模式校验；缺少字段的旧配置按 measured 重放，旧权重不能静默混入新模式。

历史 measured 全 YCB 启动在 237568 transitions 后越限 1.068°；
同规模复核杯子 1.2/world 1477 的 FAJ1 约 0.882°，固定动作重放一致。
故障前手指压桌而无手/物有效接触；糖盒也确认旧 qcmd 对应掌心已越过目标。
原快照、动作和失败日志全部保留，详见 `docs/full_ycb_training_2026-10-23.md`。
trace 的稀疏非零数累加器已修为原位更新；旧 command 大批量里的该统计作废，不据其解释力矩。
本轮不再以小批先验比较为启动前提。
**尚无收敛策略、学习抓取成功结果或真机试验。** 糖盒脚本里腕速冲高发生在手抓住后继续下压、
把盒子挤飞的时候，角度越限仍是 0°。这不是接触求解器缺陷，不再为它改积分器或接触参数。

## 此前的腕速、mimic 与手部接触响应验收

- gs_s1/V3 硬件描述：FAJ3 ±15°、FAJ1 −15°～40°；速度描述 3.14 rad/s。
  来源审计 `references/hardware/boya_gs_s1.json`；`~/ros2_botyard` 保持只读。
- 当前数值限位 **版本 2**：`solref=[max(0.002,2*dt),1]`，margin=2°，
  `solimp=[0.99,0.999,0.001,0.5,2]`。**2 ms 是限位时间常数，物理步长仍为 1 ms。**
  每个物理子步累计实际越限，超过 0.5° 就拒绝该策略步；不扩大范围，不裁剪 qpos。
  旧约束版本的 checkpoint 拒绝加载。
- 默认两腕位置增益 10、执行器速度项 0、被动阻尼 0.05、力矩上限 ±10 N·m、手部 armature=0。
  指令速度上限 0.5 rad/s 不等于实际速度上限；这些仿真参数未做实机标定。
- 64-world 同一完整快照/动作：原 4 ms 两次越限约 0.561°，2 ms 为 0°；
  但 2 ms 分支实际腕速峰值仍约 10.65 rad/s，存在明显振荡。
- 参考同级 CanonDex：只加手部 armature=2e-4 后，全局峰值约 4.13 rad/s，
  原故障 world 11 约 1.02 rad/s；仅换历史腕部 PD 未改善。那是故障快照上的中途换参。
- 网络核查固定四仓库提交、校验 13 个源文件：官方 AllegroKuka 默认 armature 也为 0，
  不能将该值本身判成错误。同为 MuJoCo 的 DexGraspBench UR10e＋Shadow 使用
  手部 armature=2e-4、腕部被动阻尼=0.5。PhysX 求解器限速不能直接搬进 MuJoCo。
- **2026-10-22 已从 reset 跑完四条候选，默认模型未改，也没有裁 `qvel`。**
  12 个世界覆盖糖盒、芥末瓶、苹果、杯子各 0.8/1.0/1.2，名义复位、无随机扰动。
  自由接近、贴下限和返回的腕速都不超过 0.57 rad/s，角度越限都是 0°。
  手指闭合后当前模型峰值 10.87 rad/s，抬起指令阶段 11.26 rad/s。
  只加惯量后分别是 8.85 和 11.99；只加腕阻尼 0.5 后是 7.52 和 8.35；
  两者合用后是 5.43 和 3.36。没有一条在闭合或抬起阶段整体低于 3.14 rad/s。
  当前、腕阻尼和合用分支的最高速度样本上，接触力矩大于执行器力矩；只加惯量时，
  最高速度样本的接触力矩为 0，但该阶段仍有穿透。合用分支的手指 mimic 误差低于 0.001 rad，
  无惯量分支在接触中达到约 0.13–0.15 rad。抬起指令已发出，物体升高仍只有数厘米，
  不能当成带载搬运完成。证据 `docs/wrist_inertia_damping_2026-10-22.md`。
- **2026-10-22 接触对照已从 reset 跑完，默认模型未改。** MuJoCo 3.16 载入时 multiccd
  已开启，geom `solref` 全是 `0.008 1`。三条为当前 8 ms、接触时间常数 4 ms、以及 8 ms
  关掉 multiccd。省略了已经低于 0.57 rad/s 的贴限位停留。自由接近仍是 0.563 rad/s。
  闭合峰值分别是 11.61、11.40、12.10 rad/s；抬起指令阶段是 10.46、18.68、8.23 rad/s。
  4 ms 把最深接触距离从约 17.5 mm 收到 7.6 mm，同时把抬起峰值加大到 18.68 rad/s。
  关掉 multiccd 后穿透仍约 17.5 mm。没有一条在闭合或抬起阶段低于 3.14 rad/s，角度越限为 0°。
  证据 `docs/wrist_contact_compliance_2026-10-22.md`。
- **2026-10-22 同机参考栈已在 CPU 3.16.0 上从 reset 跑完，默认模型未改。**
  Warp 不实现 noslip，所以这组不用 Warp。参考值为 0.5 ms、接触时间常数 3 ms、
  impratio=10、noslip=5、腕阻尼 0.5、腕增益 40、腕力矩 ±1 N·m；两腕范围未锁。
  当前 CPU 闭合峰值 11.57 rad/s，与 Warp 的 11.61 rad/s 同在糖盒 1.2 的 FAJ3。
  参考栈闭合峰值 4.97 rad/s，最深距离约 −5.2 mm，抬起峰值升到 17.26 rad/s。
  自由接近时腕力矩已经饱和在 ±1 N·m。角度越限为 0°。
  证据 `docs/wrist_reference_stack_2026-10-22.md`。

**2026-10-23 糖盒 1.2 的脚本录像已经对上末端轨迹。** 掌心从 1.070 m 降到 4 秒时的 0.811 m，
抓住后仍在下降。4.76 秒抬起阶段腕速峰值 15.75 rad/s，同一时刻掌心竖直速度 −1.24 m/s，
糖盒水平速度 0.83 m/s，随后倒在桌面上。最高只抬起 13 mm。角度越限 0°。
视频 `runs/wrist_fast_sugar_20261023/sugar_1p2.mp4`。先前的接触、惯量和参考栈对照保留，
不再把这条速度当成 MuJoCo 缺陷去改求解器。

这些动力学对照到此停止。不把上述参考栈、4 ms 或关闭 multiccd 写入默认模型，
也不再扫这些参数、加硬角度限位或写入惯量。脚本能否抓起物体仍不是开始学习的前提。

优先阅读：

0. `docs/palm_command_candidate_2026-10-23.md`：最新默认掌心修正、限位指令余量与全规模验收。
1. `docs/wrist_reference_stack_2026-10-22.md`：CPU 上的同机 Boya 参考栈对照。
2. `docs/wrist_contact_compliance_2026-10-22.md`：从 reset 的接触时间常数与 multiccd 对照。
3. `docs/wrist_inertia_damping_2026-10-22.md`：从 reset 的四分支惯量/阻尼对照及停止边界。
4. `docs/wrist_dynamics_2026-10-22.md`：完整状态对照、默认版本 2、逐子步力矩图与验收边界。
5. `docs/canondex_wrist_2026-10-22.md`：八组惯量/PD 分支及实际轨迹参考。
6. `docs/arm_hand_reference_2026-10-22.md`：官方源码核查、跨后端差异和后续验收建议。
7. `docs/paper_notes.md`、`docs/paper_environment.md`、`docs/assets.md`：论文及机器人依据。
8. `docs/retargeting_modes_2026-10-22.md`、`docs/reproduction.md`：先验候选与训练实现对应。

## 当前服务器环境：直接复用

解释器 `/home/wangrenpeng/BoyaBlindGrasp/.venv/bin/python`。不要复制其他项目环境，
不要先重装 Isaac/CUDA/Torch；CanonDex、Botyard 与其他项目工作区及依赖保持只读。

| 项目 | 当前实测版本 |
| --- | --- |
| Python | 3.12.14 |
| MuJoCo / MuJoCo Warp | 3.16.0 / 3.16.0 |
| NVIDIA Warp | 1.18.0 |
| NumPy | 2.5.4 |
| Torch | 2.14.1+cu130，包元数据 2.14.1 |
| dex-retargeting / Pinocchio / NLopt | 0.5.0 / 4.1.0 / 2.11.0 |
| pytest / Ruff | 9.1.1 / 0.17.1 |
| GPU / driver | 双 RTX PRO 6000 Blackwell Server Edition / 580.159.03 |
| 渲染 | EGL；录制时通过 PATH 使用 `.venv/bin/ffmpeg` |

早前使用物理 GPU 1，最新腕部诊断使用物理 GPU 0；先 `nvidia-smi` 看共享负载再选卡。
`CUDA_VISIBLE_DEVICES=0` 后程序内为 `cuda:0`。共享负载和首次编译耗时不能作为训练吞吐。
FFmpeg 为本地独立工具，`.venv/bin/ffmpeg` 链接到忽略的
`downloads/tools/ffmpeg-reader/bin/ffmpeg`；ffprobe 未安装。新克隆不自带这些本地文件。

新服务器先检查已有解释器、依赖/GPU再复用。兼容环境可执行 `python -m pip install --no-deps -e .`；
没有合适环境时才用 Python 3.12 创建 `.venv` 并安装 `requirements-lock.txt`。
学习环境快照为 `requirements-learning-lock.txt`，含重定向的快照为
`requirements-retargeting-lock.txt`；它们不是作者锁定版本，不应直接覆盖共享环境。

## 实现、资产与数据位置

- `task.py` / `warp_task.py`：论文重建任务、CAD 内表面覆盖、随机化、8 轴 DLS、指令积分、
  FSM、观测/reward/reset。`learning.py`：独立 actor/critic GRU、recurrent PPO、在线 DAgger。
  `train.py`：教师、学生、独立评估与任务诊断；工程参数在 `configs/reproduction.toml`。
- `cli rollout/record` 和旧 `env.py` 用于 ROS 资产/脚本诊断，旧占位 reward 不用于论文训练。
- 69 个机器人资产哈希通过，nq/nv/nu/neq=35/34/24/4；完整 UR 外观、Boya 约 218 mm 前臂、
  显式 flange/tool0/fabase 安装链、活动两腕和 4 mimic。不要退回缺失外观或前臂的旧模型。
- 桌面仍为用户指定 1.4×1.4 m、高 0.6 m；基座 (-0.6,0.15,0.6)、yaw pi；
  对象 spawn 中心 (0.25,0.15) m，离基座水平约 0.85 m。不是作者原始桌面资产。
- 共享数据根 `/mnt/public/datasets/BoyaBlindGrasp`，本仓库 `datasets` 为忽略的符号链接。
  YCB 80 包中 79 个可用网格；GraspXL 官方对象包及固定 seed 0 的 3028 实例已取得。
  本地对象清单不等于作者未公开的精确 split/质量/碰撞模型。
- **数据状态已更新：DexYCB 全量包现已下载，01–10 号、models、calibration、bop 目录均存在。**
  全量包 127,611,213,470 字节，下载器报告 SHA-256
  `f5b8d68cefde1cba71590ce1f2ed15ff611e0bf6001faea7e4396b5684942f8e`。
  本次独立核对大小并抽查每受试者一个 21×3 标签，10 帧均有限，其中两帧全 -1；
  缺失过滤仍必需。未在本轮重哈希整个大包或逐文件全量验收。
  详见 `references/datasets/dexycb_local_2026-10-22.json`；旧的“缺01–06”仅为历史状态。

## 重定向与先验结论

适配器调用已安装 dex-retargeting，未复制/修改上游核心。运动学、mimic、限位与梯度已验收；
本地适配层提供自由根、参考点处理和碰撞损失。当前三模式同等比较为 9,000 次求解。
仅拟合集选权重后，三模式原始验证姿态均 125/125 收敛、0/125 超过 2 mm 穿透。
Position 保留整手 PCA 主候选，Vector 保留指尖关系/开口保持的训练对比候选；不能宣称统一最优。

2026-10-23 已把 01–06 补进拟合集，09 仍只验证，10 未求解。新帧 750/750 收敛。
扩大后的试验先验在 09 号上混合限幅：Position 999 帧仍是 0/125 超过 2 mm，最大深度
0.201 mm；Vector 1000 帧是 2/125，最大 2.412 mm。旧的 249 帧 Position 先验保留。
两份先验仍为试验候选；本轮用户授权直接大规模训练后明确选用扩大后的 Position，默认路径未改。
不能因开始训练就认定它统一优于 Vector。证据 `docs/prior_coverage_2026-10-23.md`。
同样 248 源帧的三模式 PCA 混合后，固定验证 >2 mm 为 Position/Vector/DexPilot=0/4/4。
不能直接复用 MANO 或另一只手的 PCA。

## 验证结果与重放

最近默认 command_margin＋全部碰撞凸包/静止守卫完整 CPU/CUDA 回归
**131 passed，13 条已有 Warp 转换 RuntimeWarning，79.50 s**。
单元通过不替代前述4096-world静止验收；该全量验收未通过。
覆盖四种控制模式的 CPU/GPU 对照、重放、trace 和回归；稀疏计数器及非活动行 NaN 屏蔽已修复。
Ruff 通过；此前 pip check、69 个资产哈希通过，物理资产和依赖未改。
Warp 转换告警未修复，测试通过不等于已学会抓取。

历史 measured 控制、当前腕部物理模型：64 worlds、四对象×三尺度，两组随机轨迹各 10.08 s，以及无先验 PPO
4 次更新/8192 transitions/64 个完整回合，逐物理步最大腕角越限均为 0°；成功数均为 0。
它们是运行检查，不是 Position/Vector 先验收益对照。早前大批一步检查和旧脚本视频
不能替代当前模型的长期随机接触验收。

从仓库根目录执行；新日志/输出使用空目录，保留已有证据：

```bash
.venv/bin/python -m pip check
.venv/bin/python -m ruff check .
.venv/bin/python -m boya_blind_grasp.cli inspect
CUDA_VISIBLE_DEVICES=0 BOYA_TEST_CUDA=1 .venv/bin/python -m pytest -q
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m boya_blind_grasp.train task-smoke \
  --objects 013_apple 025_mug --scales 1 --worlds 8 --seconds 5 --output runs/handoff_task_check
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/diagnose_wrist_dynamics.py \
  --snapshot runs/wrist_dynamics_2026-10-22/before_fault.npz --output runs/handoff_wrist_replay
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/compare_canondex_wrist.py \
  --snapshot runs/wrist_dynamics_2026-10-22/before_fault.npz --output runs/handoff_wrist_candidates
```

新克隆不自带数据集、故障快照、先验、轨迹或权重。固定故障重放需要同目录的
`before_fault.npz`、`action.npy`、`report.json`；详见对应诊断文档和审计哈希。
快照恢复全部已保存 Warp/task 状态和 RNG，用于固定动作重放，不含 PPO/RNN/优化器训练状态。
GPU 接触重放非逐位确定；重复误差保留，不能称精确重现最早的 1.010° 故障。

## 后续顺序与不可破坏的约定

0. 按2026-10-24最新用户转向，优先用独立CPU抓取基线核对抓取位姿、闭合与抬升保持，
   当前3/12，继续保留全12例结果。它是工程正对照，不是开始学习的新硬门槛。
   Warp剩余支撑/求解差异作为独立支线；保留严格静止失败和全对象分布，
   不为启动而放宽训练阈值、清零实际速度或剔除对象。
1. 糖盒脚本的腕速尖峰来自抓住后继续下压、把物体挤飞，不是接触求解器缺陷。
   先前对照保留，不写入默认模型，不再为这条速度改积分器、接触或腕增益。
2. 01–08 拟合、09 验证、10 留出的姿态覆盖已经补完。按最新用户要求，已直接尝试全对象、
   4096 worlds 的 Position 教师。旧控制有角度越限，新默认完成一回合控制验收；
   不能由此宣称任意接触下腕角已保证，也不能称全部参数和数据划分都已对齐。
3. 保持全规模目标，继续核对更长轨迹中的接触/约束容量、mimic、实际速度和 reset 成本，
   不把少量更新、离线穿透或进程启动当成抓取成功。
4. 教师有有效表现后再在线 DAgger；评估30 s，目标10 cm内连续保持2 s，报告重试/耗时。
5. 持续补作者原环境与缺失超参；实机前测量响应、速度/力/延时并补带碰撞约束的 8 轴 QP。

- 掌心控制管理 UR6＋FAJ3/FAJ1；盲抓策略只输出16手指＋score。两腕不可擅自固定、删除或混入学生。
- 学生 H=5 的实测手指 q 和 q−最终 qcmd，160 输入/17 输出，不暴露臂、物体、接触或腕部信息。
  qcmd 从旧指令按限速积分，不能用实测 q 每步覆盖；接触受阻的跟踪误差必须保留。
- 保留来源、提交和哈希；CanonDex/Botyard只读，不修改共享依赖。仿真参数不得当作实测硬件参数。
- 改任务/控制语义先核对论文；行为修改运行 Ruff、pytest 和相应 CPU/GPU 动力学检查。
- Git只保留源码、配置、审计、必要机器人网格和少量图。运行数组/视频/数据/权重/缓存/下载/环境均忽略。
  `assets/meshes/*.obj` 为必要机器人网格，不能按编译产物删除。不要推送密钥、`.env`或本机认证配置。
