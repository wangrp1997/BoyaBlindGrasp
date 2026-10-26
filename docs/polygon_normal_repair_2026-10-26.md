# 凸面法向修复与全对象验证

2026-10-26。**木块厘米级接触已确认一个可局部修复的根因：编译凸面的法向错误。**
本轮实现 `simulation.mesh_polygon_normal_mode="newell_v1"`，在模型上传CPU/Warp前，
用完整非三角面轮廓的向量面积重算法向；保留多点接触、原网格顶点、质量/惯量和所有控制参数。
当前独立入口为 `configs/newell_convex_candidate.toml`，历史配置缺字段仍为 `compiled`。
这项修复不能自动证明其他几何误差、软接触重叠或整套抓取任务都已验收。

## 原因和现成依据

MuJoCo 上游 [issue #3691](https://github.com/google-deepmind/mujoco/issues/3691)
报告了相同机制：编译器只取凸面轮廓的前三点计算法向；它们近共线时，法向可能偏转或反向，
多点接触随后沿错误方向计算出很大的深度。提出的
[PR #3692](https://github.com/google-deepmind/mujoco/pull/3692) 使用完整轮廓的向量面积
（Newell方法）。本轮API实取的提案头为 `1a6b83af3edfa57e64566353bb58b7a4f2e30ad5`，
状态为closed、merged=false；不能把这个提案说成已合入的官方发布修复。
本地实现属于明确版本化的兼容修复，没有更新或修改已安装MuJoCo/Warp依赖。

CPU与Warp读取同一份编译凸面法向，所以此例在两者同时出现；不能说Warp独有。
前轮关闭MULTICCD只隔离了故障路径。本轮保留MULTICCD，仅修错误法向，也能消除该异常。
这比“关闭多点接触后静态值小了”多给出了一条可控因果证据。

## 同状态与带载验证

快照来自 `runs/contact_boundary_cpu_warp_20261026_v1/`，world3143、
`070-a_colored_wood_blocks` 1.0、2.688 s。碰撞对为拇指末节 `boya_collision_7`
与 `object_piece_16`。该代理网格的一个5点凸面，原法向和完整轮廓法向夹角 **89.03658°**。
其前三点的两条边叉积模长除以边长乘积仅0.0004989，属于近共线轮廓。
只改该一个面的法向、其他面维持原值，已足以得到与全面重算相同的这对接触。

| 同一原状态，无积分 | 原编译法向 | 完整轮廓法向 |
| --- | ---: | ---: |
| CPU最深接触 | 34.07936 mm | 0.140919 mm |
| Warp最深接触 | 34.07941 mm（前轮） | 0.140888 mm |

`runs/newell_causal_check_20261026_v1/report.json` 对网格顶点、三角面、凸面索引、
网格坐标变换、物体质量/惯量、阻尼/armature、关节范围、执行器与接触参数逐项检查，均不变。
三角面沿用编译器法向；本轮没有修复上游提案提及的另一类三角轮廓绕序问题。

另从相同状态保持同一执行器ctrl，原生CPU实际积分0.5 s（500×1 ms）：

| 同初值固定控制响应 | 原编译法向 | 完整轮廓法向 |
| --- | ---: | ---: |
| 目标接触对最大深度 | 34.07936 mm | 0.592332 mm |
| 物体最高线速 | 0.257533 m/s | 0.066194 m/s |
| 物体最终位移 | 9.99325 mm | 11.16395 mm |

这是已有手物接触状态的受控响应，**不是无手静置、原策略逐动作重放或抓取成功**。
不能把其中的最终位移用于宣称物体静止。记录在
`runs/newell_cpu_loaded_check_20261026_v1/report.json`。

## 检查与采用边界

- 原生CPU全部79型号×3尺度，按原5 s上限、连续2 s的0.5 mm/0.5°窗口检查：
  **237 passed / 0 failed**，实际检查23.69 s；不改变支撑目录或筛除对象。
  路径 `runs/newell_cpu_support_20261026_v1/report.json`。
- 完整CPU回归：**144 passed / 42 skipped / 20.86 s**；跳过项为显式CUDA检查。
- 新增CPU/CUDA专项：3 passed，涵盖上游九顶点反例的深度/法向、多点支撑动力学与CPU/Warp。
- 最终分开完成CPU144项、CUDA42项，合计186个唯一测试通过。CUDA标记选择首轮为
  40 passed / 1 failed：新增测试错误地在同一进程请求legacy，与全套support_v1冲突；
  改为继承测试环境模式后该项重跑1 passed。另补函数内开关控制的碰撞CUDA项1 passed。
  11条已有Warp数值转换告警保留；没有声称一次性完整186项绿跑。Ruff通过。
- 新模式进入资产metadata、fingerprint及checkpoint模式拒载；旧配置身份保持一致。

`runs/newell_convex_ppo_gpu1_20261026_v2/` 已结束：4096世界、237变体、4次PPO更新、
524288交互、4096完整回合，全部237变体都有回合；成功0。初始及回合后的复位均通过，
原GPU接触与生产奖励核对通过，未出现接触/约束容量或求解器迭代告警。
逐物理子步腕角越限0°、腕速峰值14.48314 rad/s、mimic峰值0.00104296 rad。
计奖边界记录如下（不是逐物理子步的接触峰值，也不等于原CAD有符号穿透量）：

| 类别 | 最大记录深度 |
| --- | ---: |
| 手/物 | 11.26312 mm |
| 物/桌 | 12.87907 mm |
| 手/桌 | 2.58252 mm |
| 手/手 | 9.93135 mm |
| 通过原CAD表面检查的手/物 | 7.91882 mm |

手/物>5 mm为136世界/343时点；通过表面检查的>5 mm为13世界/16时点。
新轨迹的木块world3143/boundary31为2.36247 mm，首32步该世界最大2.90804 mm。
新旧PPO轨迹会随物理与训练更新分叉，这个跨运行数值不是同动作因果对照；
局部修复的因果依据来自前述完全相同初值/控制或零积分实验。
**错误法向这一处已修，整批物理穿透仍未验收，不替换 `configs/verified_support.toml`。**
尤其不能只展示手/物最大值较前轮小、隐去新轨迹中仍较深的物/桌记录。
下一步优先保存新最深手物world43/boundary93和被接受汤罐world2004/boundary119，
核查双方原CAD、编译凸面（含未修的三角轮廓）及支持力，继续区分生成误差与真实带载重叠。

此前GPU0首发因共享显存不足失败；GPU1第一次启动录制128步超首回合120步上限，
由诊断发起者停止并保留启动更正记录，正确重启为v2。两次启动均不作为验收通过。
全部79个原始对象网格本轮重新计算SHA-256，79/79仍与下载清单一致。
共享GPU负载影响了墙钟时间，本轮708.15 s不作为训练吞吐结论。当前没有长预算训练。

复查入口：

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/verify_polygon_normal_repair.py \
  --capture runs/contact_boundary_cpu_warp_20261026_v1 --output runs/NEW_NORMAL_PROBE --cuda
.venv/bin/python scripts/verify_polygon_normal_repair.py \
  --capture runs/contact_boundary_cpu_warp_20261026_v1 --output runs/NEW_LOADED_PROBE --cpu-steps 500
.venv/bin/python scripts/check_verified_support_reset.py \
  --config configs/newell_convex_candidate.toml --output runs/NEW_NORMAL_SUPPORT
```

实际运行数组、快照、派生碰撞网格和录像继续忽略，新克隆不自带这些本地产物。
