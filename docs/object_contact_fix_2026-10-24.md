# 对象支撑接触修复候选：support_v1

2026-10-24。新增可选 `simulation.warp_collision_kernel="support_v1"`，
修复已定位的选面差异与离散凸体GJK漏检。默认配置仍使用历史 `legacy`；
新版本4096-world静止验收仍有1455个未通过，整批拒绝启动，不能称环境已经可训练。

## 修正与原因

实现位于 `src/boya_blind_grasp/warp_collision.py`，由 `WarpPhysics` 在编译前显式选用。
安装包保持只读；只接受已核对的MuJoCo Warp3.16.0及其两个碰撞源文件哈希。

1. 多点接触的面匹配遍历全部候选，按最小点积选最平行面，与MuJoCo CPU3.16一致。
2. 无margin的box/mesh离散凸体，支撑点搜索、单纯形最近点、重心坐标及GJK停止判据
   使用一致的float64几何计算，之后转换回原float32 EPA接口。
   其他几何类型和有margin的碰撞仍走原上游路径。

原12个冻结状态在6–7次迭代附近触发负Frank–Wolfe对偶间隙退出，
返回一个仍有1.48–17.97微米正距离的三角形，EPA入口阈值仍是1微米，随后没有接触约束。
原近接触支撑搜索会调整方向，退出判据仍使用原搜索点；三角形的浮点抵消也影响该过程。
只取消负间隙退出没有解决问题。局部投影精度修正恢复部分样本，
保持原方向后恢复11/12；将离散几何计算完整保持在float64后恢复12/12。

只在原单精度报告有限正距离时回退的版本虽然恢复了全部168个历史漏检帧，
连续轨迹仍出现新的漏检。最终候选对上述离散凸体直接采用一致的高精度路径，
避免假分离结果绕过回退。没有增大接触margin、修改EPA入口阈值或扩大物理几何。

桌面、对象质量/惯量、随机化、1 ms步长、接触时间常数、腕部/手指参数及严格静止守卫均保留。
没有改写实际速度，也没有剔除未通过对象。

## 已验证的范围

- 原积木/泡沫砖/杯子/飞机A的168个漏检状态全部恢复接触。
- 对同168个状态抬高10 mm的明确分离负对照，CPU和新Warp均为零接触。
- 合成扫描形状在96组旋转和±10微米、±0.1 mm、±1 mm间隙下，CPU设备和CUDA设备
  的新GJK都正确区分穿透与分离。
- 六个原记录样本，在原箱体桌面上继续模拟1 s，新版本均没有无接触子步。

| 型号 | 原Warp最大位移 | 新版本最大位移 | 新版本无接触子步 |
| --- | ---: | ---: | ---: |
| 积木G | 22.025 mm | 0.963 mm | 0/1000 |
| 泡沫砖 | 8.668 mm | 0.666 mm | 0/1000 |
| 布丁盒 | 8.359 mm | 0.489 mm | 0/1000 |
| 芥末瓶 | 0.277 mm | 0.124 mm | 0/1000 |
| 杯子 | 0.061 mm | 0.058 mm | 0/1000 |
| 飞机A | 0.066 mm | 0.000954 mm | 0/1000 |

上述1 s从原4 s物体状态开始，包括初始残余运动消退；不是原4096-world完整状态重放。
只有一个物体和原箱体桌面，不含机器人。原始轨迹和新数组均保留。

## 全量仍未通过

`runs/object_contact_fix_20261024_full4096/`：79对象×3尺度，237/237凸包，
4096 worlds、seed0、同一Position先验，直接贴桌、相同质量和姿态随机化。
采用 `support_v1` 后2641个世界曾满足个体静止条件，1455个未满足，整批拒绝启动。
前一版本相同名义配置两次3475/3483个未通过，GPU接触不逐位确定。

新版本明显降低严格失败数量，但不能认定剩余1455个都是真实滚动，
也不能由六型号样本无漏接触推断全237变体都没有其他数值问题。
剩余失败需要继续按支持接触、位移/转角和连续速度轨迹区分；守卫没有放宽。
其中783个未通过世界在5 s末帧的速度已低于阈值，仍未获得连续0.2 s的接受窗口，
不能用末帧速度代替连续验收。
该统计不是训练成功率，本轮没有启动PPO。

## 兼容性与运行

缺字段保持 `legacy`，该模式保留旧对象库metadata和fingerprint。
`support_v1`有独立metadata/fingerprint，检查点模式不匹配被拒绝；快照身份也包含该版本。
Warp缓存生成的碰撞核，因此一个进程只允许一种内核模式；历史重放使用独立进程。

```bash
CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/audit_reset_stability.py \
  --data-root /mnt/public/datasets/BoyaBlindGrasp \
  --prior runs/prior_coverage_20261023/position_rank6.npz \
  --worlds 4096 --seed 0 --warp-collision-kernel support_v1 \
  --output runs/FRESH_CONTACT_RESET
CUDA_VISIBLE_DEVICES=1 BOYA_TEST_CUDA=1 BOYA_TEST_COLLISION_KERNEL=support_v1 \
  .venv/bin/python -m pytest -q
```

冻结探针和连续轨迹使用 `scripts/probe_object_support.py`、
`scripts/diagnose_object_support.py` 的 `--robust-fallback` 诊断选项。
该选项名保留实验入口；最终离散凸体路径直接使用高精度计算。

源码对照与前轮网络核查见 [原因诊断](object_support_cause_2026-10-24.md)。
本轮产物、源码哈希和最终验证见同名references JSON。

完整新模式CPU/CUDA回归：135 passed、10条已有Warp转换告警、151.67 s。
默认legacy的reset/完整快照重放专项：26 passed、2条相同类型告警、68.09 s。
Ruff及diff检查通过；告警没有在本轮修复。安装包和物理资产哈希保持一致。
