# 当前阶段与下一步

## 已实现

- 独立 Python 包与虚拟环境，锁定 MuJoCo/Warp 版本。
- 可搬移的 UR16e + V3.2 右手资产快照、来源提交及哈希检查。
- 24 执行器完整动力学场景；两腕活动；4 个从动约束；自由刚体对象。
- UR 官方完整 DAE 外观、Boya 218 mm 前臂 CAD、显式 flange/tool0 安装链；显示与碰撞分离。
- 沿用 CanonDex ROS 基座变换；调试桌面为 1.4 × 1.4 m、高 0.6 m，基座位于宽度中心；非原论文场景资产。
- 8 关节掌心 SE(3) DLS 控制；独立 16 手指目标；18 关节硬件指令合并。
- 论文 Eq. 4 限速指令积分、Eq. 3 历史观测、Eq. 1 可拟合姿态先验。
- 可逆 grasp score FSM、CPU reach/lift 参考环境、教师/critic 特权观测。
- 教师/学生网络架构与全动作蒸馏损失；检查、渲染、脚本诊断入口。
- MuJoCo Warp 多 world 物理步进检查入口；不是完整 GPU RL 环境。

## 环境验收目标

优先取得并复用原论文环境（桌面、世界坐标、物体和任务配置），只替换机器人及必要适配。
当前 ROS 桌面仅用于资产诊断。已保存官方交互回放并解析；其没有公开原始 MJCF 和桌面接触配置。
见 [原环境来源与缺失项](paper_environment.md)。

## 后续顺序

1. 核对实物安装方向，测量 Boya 位置响应/限速/限力/反馈时延，建立可辨识的执行器模型。
2. 依据 CAD 表面与接触法向定义 inner-hand coverage；修正 reward、spawn、预抓姿态和掌心偏移。
3. 把 palm DLS、指令积分、状态机、观测、reward 和 reset 搬到设备端；验证 CPU/Warp 接触和
   mimic 偏差，选择 world 容量与接触缓冲后再扩展至数千环境。
4. 建立 YCB 对象清单、碰撞模型、split、质量/尺度元数据及域随机化；从 DexYCB 重定向 Boya
   姿态拟合 PCA（无 PCA 版本可作为消融）。
5. 完成 recurrent PPO 教师：循环状态与 episode mask、非对称 critic、score 动作、检查点及日志。
6. 完成在线 DAgger：学生 rollout，教师在学生访问状态上标注；维护教师 RNN 状态与 reset mask。
   随机数据上的 MSE 或离线模仿不能替代在线 DAgger。
7. 按 30 s、目标 10 cm、连续保持 2 s 评估，区分每次尝试成功率、允许重试成功率和耗时。
8. 实机适配与带碰撞约束的 8 轴控制，记录最终 qcmd 和时间戳；再验证更换 arm controller。

当前没有训练 checkpoint、PPO/DAgger runner、多对象训练集或实机试验结果。
