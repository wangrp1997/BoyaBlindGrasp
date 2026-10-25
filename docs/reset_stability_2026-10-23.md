# 静止起点与全部对象碰撞网格

后续已按用户要求取消1 mm间隙，直接贴桌初始化。当前全量失败3475个，增大桌面摩擦到1.0
仍失败3485个。以下3480个为前版1 mm历史基线，最新见[直接放置与摩擦对照](direct_placement_2026-10-23.md)。

## 手势结论更正

原速视频正常地张手接近，1.764 s 后接管才开始收指。不能从这条未收敛轨迹判定
“初始握拳”或“PCA 先验必然妨碍抓取”。本轮保留张手、engage、动作初始化和 score FSM。
把张手目标代入现有 Position PCA 混合，四指屈曲最大约 7.19°，并不会直接成为握拳；
原记录接管前的网络物理目标已经含约 25–77° 的屈曲。本轮不据此修改论文 Eq. 1。

重定向已用于前面的全量训练：01–08 拟合的 999 个 Boya 姿态生成 rank6 Position PCA，
加载 `runs/prior_coverage_20261023/position_rank6.npz`，SHA-256 为
`a0f9ac83b997a452a52f988bd72c9279fbae4e11725d006b982c1446ed7d5ee1`，beta=0.5。
先验混合手指目标，随后限幅和 Eq.4 限速积分；未 engage 时固定张手覆盖策略目标。
它不负责臂接近、对象静止、力闭合判定或抬升轨迹。

## 已修正的确定缺陷

旧 reset 等待固定 0.2 s 后就建立对象估计并启动回合，没有静止判据。
默认增加 `settle_mode=stationary_v1`：在普通动力学中等待，物体连续 0.2 s 保持
线速度不超过 0.002 m/s、角速度不超过 0.02 rad/s，且质心仍位于桌面范围，才接受初态。
最大等待 5 s；超时拒绝策略步。上述阈值是明确的工程候选，不是作者公开参数。
不靠改写实测速度、焊接对象、筛除对象或重新采样来通过检查。
并行世界各自保存首次接受的完整积分状态；部分重置失败也恢复其他世界原状态。

加入验收后发现对象库编译缺陷：编译时只有第一个对象被真实碰撞 geom 引用。
其余网格只是 asset，旧全 YCB 库只有 1/237 个网格有 `mesh_graphadr>=0` 和碰撞多边形。
运行时改 `geom_dataid` 不会补齐这些编译数据。
合成 0.8 倍方块单独编译有四点桌面接触、可以静止；切入旧对象库后只有一点接触并持续旋转。
这支持修正本项目的对象库，不是去扫求解器或腕部参数。

现在以 `objects.collision_mesh_compilation=all_convex_hulls_v1` 请求全部网格编译凸包。
MuJoCo 的 mesh `inertia=convex` 可触发该过程；**运行时仍显式采用旧模板的物体质量、
惯量和质心定义**，几何模板适配编译后的网格坐标。机器人资产、腕部、接触、积分器不改。
单元检查核对全部选择项的图/多边形、切换网格与独立编译的落稳结果，以及旧/新物体惯量一致。

依据：[MuJoCo 3.16.0 编译源码](https://github.com/google-deepmind/mujoco/blob/3.16.0/src/user/user_mesh.cc)
中的 hull/polygon 构建分支，及 [mesh inertia 文档](https://mujoco.readthedocs.io/en/stable/XMLreference.html#asset-mesh-inertia)。
上游源码已通过网页读取；直接下载失败，本轮不虚报源码文件 SHA 或已核对的提交 SHA。

旧配置缺少新字段时保留旧编译/固定等待行为及旧 metadata/fingerprint，供历史重放。
新环境拒绝静默加载旧碰撞编译方式的 checkpoint。历史视频和数组不覆盖。

## 4096 世界实测边界

`runs/reset_stability_4096_20261023_v1/`：全 79 YCB×3 尺度，seed0、4096 worlds，
加载同一 Position 先验。**237/237 网格都有凸包/多边形，但严格静止验收失败。**
616 个世界曾通过个体验收；3480 个世界在 5 s 内没有满足连续静止条件，整批未获准开始回合。
原视频 world369 不在失败列表中。仍不能据此宣称全部对象的起始静止已经解决。

未通过世界在 5 s 时的速度中位数约 0.00316 m/s、0.08374 rad/s，95 分位约
0.01284 m/s、0.61442 rad/s；不能笼统将全部未通过都叫作数值微抖，也不为通过验收放宽阈值。
需继续区分真实漂移/滚动、支撑接触及数值振荡；不启动新长预算训练，不把单元测试通过当成
全量环境可用。原四更新及腕速录像使用旧碰撞编译，保留为历史，不替代新环境验收。

命令：

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/audit_reset_stability.py \
  --data-root /mnt/public/datasets/BoyaBlindGrasp \
  --prior runs/prior_coverage_20261023/position_rank6.npz --worlds 4096 --seed 0 \
  --output runs/FRESH_EMPTY_RESET_AUDIT
```

完整机读证据见 `references/reset_stability_2026-10-23.json`，含原始全量失败、源文件和先验哈希。

最终 CPU/CUDA 回归为 127 passed、12 条已有 Warp 转换告警、83.94 s，Ruff 和 diff 检查通过。
另独立核对杯子/飞机×三尺度，质量/惯量/质心完全相同，源顶点坐标最大差约1.48e-8 m；
历史全量录像配置重新构建的 metadata/fingerprint 与保存记录完全相同。
