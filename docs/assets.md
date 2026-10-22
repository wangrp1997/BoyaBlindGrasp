# 资产与真机接口

服务器现有硬件描述仓库 `~/ros2_botyard` 的只读核查见 [腕部限制来源与修正](wrist_limits.md)。
当前 gs_s1/V3 与原 V3.2 快照的两腕角度一致；数值限位适配发生在运行时，69 个机器人资产快照未改。
离线人机关键点与实际 CAD、base 关节和轴向运动的对应见
[关键点图与手根核查](landmark_alignment_2026-10-22.md)。
图中 body 原点是工程对应点，尚不等于人机解剖或指腹接触标定。

## 完整外观与来源

UR16e 的关节、惯量和臂长来自 CanonDex `outputs/ur16e_boya.urdf`。
显示改用 UR 官方 description 中的 DAE：基座、肩部、腕部共用 UR10e 网格，上臂和前臂用 UR16e 网格，
与原 URDF 的 visual 引用一致。7 个臂段的全部表面转换成 20 个按材质分开的 OBJ，共 129620 个三角面。
转换保留每个实例的变换、原始法线索引和材质颜色；应用逆转置法线变换，跳过无表面的 CAD 构造线。
原 DAE 同时保存于 `assets/sources/ur_visual/`，可审计转换来源。

显示网格为 group 1、mass=0、contype=conaffinity=0。碰撞网格为 group 3，保留上游碰撞用途；
常规截图和视频隐藏碰撞组。因此不会把碰撞凸包显示成机械臂外壳，也不会因增加外观而改变连杆质量。
现有 STL 接触仍按 MuJoCo 凸包处理；这次修正不等于完成精细凹面接触或软材料建模。

手部采用 `botyard_ws/src/ros2_botyard/dexhand_description/mjcf/v3_2/right_dexhand.xml`，
按当前 V3.2/gs_s1 右手 xacro 生成，保留 CAD 惯量、关节轴和限位、18 个位置执行器、
4 个 1:1 mimic 约束及相邻碰撞排除。没有混用 CanonDex 的旧 tendon-spin 手模型。

Boya 前臂用原始 `meshes/gs_s1/fabase.STL`，尺寸约 109.85 × 92.48 × 218 mm。
源文件在 `meshes/fabase.STL` 的兼容链接最终指向该文件；快照保留原始字节。
前臂、腕部和手掌均使用真实 CAD。原始纯黑材质仅在显示副本上调整为炭黑，并改善背景照明。
Botyard `ur_with_dexhand.urdf.xacro` 中透明的 300 mm 圆柱是规划碰撞代理，没有把它当作真实外壳。

## 安装链与临时调试工作台

安装对照 CanonDex `third_party/ur_ros2/ur_by_description/urdf/ur_by.urdf.xacro`，
并与 Botyard `dexhand_description/urdf/ur_with_dexhand.urdf.xacro` 交叉核对。
两者均将手固定到 UR 的 `tool0`，绕其 Z 轴旋转 pi。
原手 MJCF 用于独立桌面展示的 `euler=1.5708 0 -1.5708` 已移除。
现在显式保留 `wrist_3_link → flange → tool0 → fabase` 固定帧，组合变换与 CanonDex 的
`arm_to_boya` 一致，并在多个关节姿态下验证。实物适配器与现场安装方向仍需实际测量确认。

复现目标是保留原论文环境、仅换机器人，详见 [环境来源核查](paper_environment.md)。
下面工作台只用于机器人资产调试，不能作为最终复现环境验收。

当前调试工作台由 CanonDex 上述 ROS 场景的 box 调整为 **1.4 × 1.4 × 0.6 m**，
桌面高度保持 **0.6 m**。中心为 (-0.1,0.15,0.3) m，X 范围 [-0.8,0.6] m、
Y 范围 [-0.55,0.85] m；宽度中心线 y=0.15 m 与机械臂基座重合，基座左右各 0.7 m。
安装端边缘 x=-0.8 m，基座、物体和掌心目标沿用原调试坐标。
机器人基座位于 (-0.6, 0.15, 0.6) m，总 yaw 为 pi（原 xacro 的两次 90 度旋转）。
ROS 中该桌面只有 visual；本项目给 box 增加接触，并添加地面和灯光。
尺寸和宽度居中是用户指定的调试场景调整，未改动上游 xacro 快照。
Botyard 另一装配文件使用 2 × 2 × 0.6 m 桌面、基座 (0,0,0.6)，本项目未混用两套世界坐标。

**桌子不是《See to Reach, Feel to Grasp》原项目资产。** 手头论文没有给出准确尺寸/CAD，
此前核查作者网站时源码仍未发布。当前选用本地 ROS 工作台作为可追溯的工程配置。
物体初始中心 (0,-0.025,0.631) m、掌心相对物体偏移 (-0.10,0,0.10) m，属于本项目脚本调试设定。
`palm_control` 仍位于 palm body 原点，不等同于 ROS 的额外 `palm_center` TCP；更改该控制参考点时
必须同时重标预抓姿态与目标偏移。

所有原始快照、转换结果和来源提交记录于 `assets/manifest.json`，当前验证 69 个文件的哈希。
运行时无需访问 CanonDex/Botyard 或安装 COLLADA 解析器；重新构建资产需安装可选 `assets` 依赖。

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
