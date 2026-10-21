# 资产与真机接口

## 选用来源

机器人臂段来自 CanonDex `outputs/ur16e_boya.urdf` 的 UR16e 参数、惯量与 `arm_to_boya` 安装关系。
UR16e 的部分基座/腕部网格由上游描述包共用 UR10e 网格；上臂与前臂使用 UR16e 网格。
导入器用上游 collision STL 同时显示臂段，省去 DAE 材质依赖；这不影响保留的臂长、关节轴和惯量。

手部选用 `botyard_ws/src/ros2_botyard/dexhand_description/mjcf/v3_2/right_dexhand.xml`。
该文件按当前 V3.2/gs_s1 的右手 xacro 生成，保留 CAD 惯量、关节轴和限位、18 个位置执行器、
4 个 1:1 mimic 约束及相邻碰撞排除。比 CanonDex 当前引用的旧 tendon-spin 手模型更贴近
当前 ROS 描述。没有混入目录上层更旧的 MJCF，也没有混入已固定腕部的 grasp_baseline 场景。

原手 MJCF 的 fabase 桌面摆放旋转 `euler=1.5708 0 -1.5708` 已移除，改为挂接在 UR wrist_3_link
下并使用 CanonDex 的固定安装变换。实物法兰和适配器的最终尺寸/方向仍需现场对照确认。

所有复制文件及原始提交写入 `assets/manifest.json`。原源文件和新的 portable XML 分开保存，
运行时不访问 CanonDex/botyard_ws；source URDF 中保留的绝对路径仅供审计，不用于加载。

## 关节与通信

运动链：`UR6 -> fabase -> FAJ1 -> falink1 -> FAJ3 -> pmbase -> palm -> fingers`。
ROS 的命令排列却为 `FAJ3, FAJ1, THJ4..1, FFJ4..2, MFJ4..2, RFJ4..2, LFJ4..2`。
顺序不等于运动链顺序，也不等于底层 SDK 的 mask 顺序，所有映射按名字建立。

现有驱动提供 `/dexhand_controller/commands` 和 `/joint_states`。硬件层将 position/velocity/effort
映射为 SDK angle_rad/speed_rad/torque。机器人策略输出的是关节位置目标，不能把 ROS effort
或 SDK int16 torque 字段直接等同为 SI 关节力矩控制。位置模式还会补充默认速度和力度。

Jazzy 当前实现注明 ros2_control 100 Hz、EtherCAT PDO 2 ms、I/O 轮询间隔 1 ms。
Humble 源码另有 10 Hz I/O 实现。这些是源码设定，不是对当前实机吞吐和反馈新鲜度的测量。
实时控制循环快不意味着每帧反馈都来自新硬件采样。

现有 UR 控制器配置仅列 6 轴。新项目需协调 8 轴求解掌心位姿，再将 UR6 目标送 UR 控制器、
两腕和 16 手指目标合并送 Boya 控制器。当前完成了仿真 DLS 和合并函数；没有发送真机命令。

## 动力学边界

- 手模型 kp=10、粘性阻尼 0.05、执行器限幅 ±10 是源模型仿真参数，未标定。
- UR kp=2000、kv=100、armature=0.1 为本项目仿真初值；执行器力矩上限来自 URDF。
- 全机器人使用 MuJoCo body gravcomp=1；腕部保留现有手部伺服参数，未锁定。
- STL 刚体凸包接触不是绳驱动、软硅胶变形或触觉阵列仿真。没有新增突出 CAD 表面的指腹代理。
- condim=3，摩擦 0.5、solref=0.008 1 为调试设定，不能称作真实材料参数。
- 对象为自由 box，质量 0.08 kg；未加入对象 weld、支撑约束或每步状态重置。
- 内部位置环、速度/力度字段语义、延迟、死区、回差、限幅与摩擦仍需辨识。
  这些决定 q-qcmd 在真实硬件上是否提供与训练一致的接触线索。
