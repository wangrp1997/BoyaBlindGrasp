# 原论文环境作为复现基准

验收目标：保留《See to Reach, Feel to Grasp》的原始环境，包括桌面/支撑面、
世界坐标、物体资产、物体分布和任务配置；替换 UR16e + Boya 机器人，以及必要的机器人接口与控制适配。
本地 ROS 场景仅用于机器人模型诊断，不代替论文环境。

## 已核查的公开来源

2026-10-21 核查：

- [作者项目网站](https://blindgraspreflex.github.io/) 仍显示 **Code (Coming Soon)**。
- 作者公开账号及按论文标题搜索，只找到
  [项目网页仓库](https://github.com/blindgraspreflex/blindgraspreflex.github.io)。
  尚未找到公开的训练仓库或原始 MuJoCo 环境下载入口。
- [官方 Apple 仿真回放](https://blindgraspreflex.github.io/assets/viser/apple.html)
  提供独立的 Viser 录制，已在开发机原样下载并审计。HTML 按用户要求不纳入 Git，
  新机器可按下方命令重新下载；来源与哈希保留在审计 JSON 中。
- [解析结果](../references/paper/environment_audit.json) 记录原网页和嵌入录制的 SHA-256、
  Viser 版本、消息类型、网格列表与地面显示信息。

## 回放能确定什么

该录制使用 Viser 1.0.30，时长 9.232 s，包含 68 个 mesh 消息、场景变换、相机、灯光和显示网格。
`/floor` 为 `GridMessage`，宽高 1.25 × 1.25 m、格距 0.05 m、位置 (0.55,0.11,-0.012) m。
这些数值是官方**回放的显示参数**，不能解释为训练用桌子的实际尺寸、高度或碰撞参数。
录制没有提供原始 MJCF、桌面碰撞形状、摩擦、接触求解器参数或训练环境随机化配置。

论文 Fig. 3 将物体位置报告为相对机器人基座的 x/y，标出训练 spawn 区域；
实验使用 YCB 多尺度对象和 MuJoCo Warp。桌面 CAD、完整对象清单/尺度和随机化数值没有在手头论文中公开。
不能将网页显示网格、真机视频中的实体桌面和训练中的物理支撑面当成同一个已知资产。

新机器按需下载后复核（下载需要网络；解析不执行网页脚本）：

```bash
.venv/bin/python -m pip install -e '.[assets]'
mkdir -p references/paper
curl -fL https://blindgraspreflex.github.io/assets/viser/apple.html -o references/paper/apple.html
# 对比下载文件的 SHA-256 与 environment_audit.json；网站更新时保留新旧差异。
sha256sum references/paper/apple.html
.venv/bin/python scripts/audit_paper_environment.py --output runs/paper_environment_audit.json
```

## 当前实现的准确状态

最新算法、数据与服务器检查见 [reproduction.md](reproduction.md)。公开 YCB 和 GraspXL 已下载，
新任务实现多对象 CPU/Warp 任务和 PPO/在线 DAgger；这些进展没有补齐作者原始环境的缺失证据。
新任务沿用临时桌面并显式标记为 `paper_based_reconstruction`，原环境仍为 false。

- 已修正的机器人资产保留：UR 官方完整外观，Boya 原始 218 mm 前臂 CAD，
  `wrist_3 → flange → tool0 → fabase` 安装链，两腕活动、16 个独立手指与 4 个从动关节。
- `assets/scene.xml` 仍是临时 ROS 资产调试场景：按用户要求调整为 1.4 × 1.4 × 0.6 m，
  机械臂基座位于宽度中心线，桌面仍高 0.6 m。
  manifest 和 `inspect` 明确返回 `scene_role=ros_debug_only`、`original_paper_environment=false`。
  该场景的成功加载、运行或视频均不代表原环境复现完成。
- 获得原环境后保留其非机器人资产与物理/任务参数，对机器人基座帧、工具安装、关节映射和增益
  做明确适配，逐项记录差异。世界坐标与 spawn 不再沿用当前 ROS 调试值。
- 论文策略周期 84 ms 可保留；Boya 当前因 mimic 约束使用 1 ms 物理步长。
  此类必要机器人适配应报告为差异，不能声称所有仿真参数完全相同。

原始环境文件目前不可得，因此“完整原环境，仅替换机器人”的验收项仍未完成。
在作者发布前，任何依据图示或回放制作的可运行替代环境都必须标明重建来源和缺失参数。
