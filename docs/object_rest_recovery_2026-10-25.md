# 原对象库的静置恢复：初始支撑姿态与正式任务验收

2026-10-25。本轮保留原79个YCB型号、三尺度/237变体，新增显式恢复配置
[`configs/verified_support.toml`](../configs/verified_support.toml)。正式CPU复位237/237通过；
正式Warp复位seed0为4096/4096通过；新seed1的4096世界复位全部通过，随后再自由静置5 s，
全部始终在相对返回初态的0.5 mm/0.5°以内。没有启动正式训练。

## 已查明的关键原因

旧初始化把原始网格坐标朝向加小幅随机roll/pitch/yaw后，仅平移最低点到桌面。
这保证几何贴桌和零初速，**没有保证初始支撑平衡**。重力一直存在；接触反力不通过质心时
会产生转矩，即使没有机械臂接触或人为外力，物体仍会倾倒、滚动或摆动。

对实际编译的凸包，将保留的质心投影到每个支撑三角面，检查投影是否在面内。
清洁剂瓶的8个失败初态，距离最近的稳定面朝向约79.6–84.9°。
旧world863在CPU前5 s实际位移范围约223 mm、最大转角128.5°，之后才稳定；
它不是从加载开始就应保持不变的平衡姿态。这也不能推出所有型号都存在同样问题。

旧5 s等待上限也不足以覆盖所有真实落稳过程。同一瓶子在单世界Warp中约6.93 s才出现
连续2 s稳定窗口；换用每步CPU生成的接触点后约7.07 s，仍超过5 s。
CPU只把每步位置/速度量化为float32，并没有复现该瓶同样的长期摆动。
这些对照不支持将剩余运动全部归因于GJK或float32本身。

**尚未唯一定位每项CPU/Warp轨迹分叉的数值环节。** 此前47个零约束力子步的完整
warmstart/缓存原因仍是独立问题；本轮没有宣称修好所有碰撞与求解问题。
原已确认的选面/GJK漏检仍通过版本化`support_v1`处理，安装包保持只读。

## 没有采用的简化办法

保持同一4096批次的完整初态、质量/增益随机化、控制和外力完全一致，仅将诊断观察上限
从5 s延长到20 s：4017通过、79未通过。同一次20 s轨迹中，3936在5 s内通过、
81在5 s后才通过，最晚17.14 s。5 s独立原运行是3942通过；GPU轨迹非逐位确定，
不能将两次运行通过数之差直接当成完全相同的逐世界改善数量。
20 s后仍未通过的为糖盒14、香蕉24、柠檬40、壁球1。

另试只取几何上质心投影余量最大的稳定三角面，全部4096在5 s内有4036通过、60未通过；
剩桃子53和壁球7。这个统一启发式引入了新的桃子失败，不能作为通用初始化默认。
其结果以及“最近稳定面”不能恢复全部香蕉/柠檬的失败均保留。

## 恢复实现

从上述实际动力学记录中，为每个对象/尺度选取一个已通过reset、且记录末连续2 s
位置/转角均在0.5 mm/0.5°内的真实姿态。合并来源覆盖237/237变体，不排除任何型号。
清单为[`references/ycb_support_poses_2026-10-25.json`](../references/ycb_support_poses_2026-10-25.json)。

新任务模式为`task.spawn_orientation="verified_support_pose_v1"`：

- 初始朝向使用清单中的稳定倾角，再施加随机世界竖直轴yaw；保留位置、质量、增益等随机化。
- 仍按真实碰撞几何最低点贴桌，初始速度按正常reset设零；开始步进后不再改写物体状态。
- 连续位姿窗口仍为2 s、0.5 mm/0.5°，每1 ms检查，最长等待仍5 s。
- 物体保持自由刚体，测量期间没有焊接、休眠、清零实测速度或播放物体轨迹。
- 清单绑定原始网格SHA及质心坐标系。模式/清单进入fingerprint和metadata；
  常规checkpoint加载拒绝跨模式或不同清单，历史缺字段仍为`mesh_frame`。

实现位于`support_poses.py`、`task.py`和`warp_task.py`；CPU与GPU使用相同的姿态清单和
世界yaw组合。GPU部分reset仍保留其他world的完整积分状态。机器人、活动两腕、手指先验、
掌心控制、接触物理参数、奖励、score与学生160输入/17输出语义均未改变。

`configs/reproduction.toml`保留旧`mesh_frame`和历史legacy碰撞默认，便于重放。
**使用恢复路径必须显式指定`--config configs/verified_support.toml`。**
该配置同时选择已验证的`support_v1`。旧配置的全分布问题不因新增配置而自动消失。

## 正式验收

| 检查 | 结果 |
| --- | --- |
| 实际CPU任务，79×3个名义复位 | 237/237通过，均等待2 s；目标来自实际落稳位置 |
| 实际Warp任务，seed0，4096世界/237变体 | 4096/4096通过；个体等待2.000–2.101 s |
| 新seed1，4096世界/237变体 | 4096/4096通过；个体等待2.000–2.101 s |
| seed1复位返回后再自由静置5 s | 4096/4096在0.5 mm/0.5°内；最大0.254063 mm/0.319494° |
| 全程手/物接触 | 上述GPU复位与5 s观察均为0 |
| 首个84 ms控制步 | 8世界完成；观测、奖励有限；不是抓取成功 |
| 完整CPU/CUDA回归 | 159 passed，12条已有Warp转换告警，136.44 s |
| Ruff / diff检查 | 通过 |

原速物理步保持1 ms。seed0整批诊断在所有world已接受后的第2.110 s结束；
2.101 s是最晚个体接受时刻，两者不矛盾。每个world返回其真实接受时刻状态。

运行证据：

- `runs/verified_support_task_4096_seed0_20261025/`：正式GPU复位；`source_at_run/`保存实测源码。
- `runs/verified_support_cpu_237_20261025/`：全部237变体CPU名义复位。
- `runs/verified_support_hold_4096_seed1_20261025/`：新seed复位、完整返回状态、后续5 s逐毫秒轨迹。
- `runs/verified_support_first_control_20261025/`：首个控制周期。
- `runs/verified_support_regression_20261025.log`：完整回归。
- `runs/pose_gate_support_20s_4096_20261025/`：相同初态延长观察的反例。
- `runs/pose_gate_stable_support_4096_20261025/`：统一几何启发式的反例。

早期探针v1因CUDA图捕获接口失败、v2因CPU接触frame展平格式失败，均非环境动力学失败；
日志和当时脚本仍保留。旧20 s单瓶探针把“观察期首个稳定窗口”写在acceptance字段中，
超过5 s不代表通过原5 s验收；新版已区分`first_stable_s`与原截止时间内的acceptance。

## 复现边界

这是**重建环境的复位适配**。保留全部几何型号和尺度，不等于保持作者未知的初始朝向分布。
每变体当前只有一个验证姿态，配随机yaw；该模式不施加原始随机roll/pitch。
`original_paper_environment=false`继续保留。若作者发布reset/稳定姿态，应再逐项对齐。
GraspXL泛化评估需要独立准备其姿态清单，不能直接使用仅覆盖YCB的本清单。

通过静置与回归不等于学会盲抓，也不保证任意手接触、无限时间或任意新随机化都稳定。
目前无需为本轮初始化问题永久剔除9个型号，也无需从其他数据集凑数；
下一阶段可以使用显式恢复配置验证教师学习，同时继续记录手部接触、mimic和实际腕速。

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/diagnose_initial_object_motion.py \
  --config configs/verified_support.toml --data-root /mnt/public/datasets/BoyaBlindGrasp \
  --prior runs/prior_coverage_20261023/position_rank6.npz --worlds 4096 --seed 0 \
  --output runs/FRESH_VERIFIED_RESET
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/check_verified_support_hold.py \
  --prior runs/prior_coverage_20261023/position_rank6.npz --worlds 4096 --seed 1 --seconds 5 \
  --output runs/FRESH_VERIFIED_HOLD
CUDA_VISIBLE_DEVICES=0 BOYA_TEST_CUDA=1 BOYA_TEST_COLLISION_KERNEL=support_v1 \
  .venv/bin/python -m pytest -q
```

来源、失败证据和哈希见同名`references/object_rest_recovery_2026-10-25.json`。
