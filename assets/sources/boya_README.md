> 当前初始指腹抓取入口：[grasp_baseline](grasp_baseline/README.md)。直接使用现有 CAD 指腹表面，五路三维接触力，四指无支撑保持已验证；运行依赖和通用环境配置见该说明。以下是基础左右手模型说明。

# Botyard V3.2 MuJoCo 模型

本目录沿用已适配的 V3.2 模型。上游的 `dexhand_type:=gs_s1` 对应合并前的原 V3 模型，`gs_s2` 对应 V4；ROS 启动使用 `gs_s1`。生成脚本固定选择 `gs_s1`，现有模型通过兼容网格路径读取相同的 STL。

这里是按当前 `urdf/dexhand.urdf.xacro` 重新生成的左右手模型。源是 V3.2 的 `forearm_macro.xacro`、`left_hand_macro.xacro`、`right_hand_macro.xacro` 和 `meshes/` 里的 STL。`forearm_macro_for_mujoco.xacro` 停在 2025-08，仍引用已删除的旧前臂网格，生成时不使用它。

`../dexhand.xml`、`../left_dexhand.xml`、`../right_dexhand.xml` 和 `../meshes/` 是更早的模型，不要和本目录混用。

## 这是什么

模型保留 URDF 的连杆、关节轴、限位、质量和惯量。固定关节不合并掉坐标系，指尖 `*tip` 和 `central` 仍在。

场景安装姿态与旧 `left_dexhand.xml` / `right_dexhand.xml` 相同：根连杆 `fabase` 使用 `euler="1.5708 0 -1.5708"`、`eulerseq="XYZ"`，把 URDF 默认的竖直安装改成桌面手操作常用的平放位姿。手指相对掌坐标系的关系不变。

驱动是运动学近似，不是还原后的绳驱动：

- 18 个位置执行器，顺序与 `dexhand_joint_controller` 一致：`FAJ3 FAJ1 THJ4 THJ3 THJ2 THJ1`，然后四指的 `J4 J3 J2`。
- `FFJ1 MFJ1 RFJ1 LFJ1` 是从动关节，与 URDF `<mimic multiplier="1" offset="0">` 以及硬件接口里的 `coupled_joint_names` 一致。约束是 `q_child = q_parent`，`polycoef="0 1 0 0 0"`。
- 位置增益 `kp=10`，关节粘性阻尼 `0.05`，力矩饱和 `±10`（xacro 里的 `joint_effort`）。`kp` 和阻尼没有标定，只为了在 CAD 惯量下做小幅位置跟踪。验证时指令在 0.2 秒内斜坡上升到约 0.08 rad。直接把控制量阶跃到较大角度时，CAD 惯量很小，第一步速度仍会偏大；这不是另外加的限速器。
- 没有 tendon、力传感器或触觉阵列。

碰撞使用 STL。MuJoCo 接触用网格凸包。父连杆，以及在关节限位采样里凸包穿透的距离为 2 的相邻连杆，写入了 `<contact><exclude>`。指间等更远的碰撞仍保留。场景地面的 `contype="0"`，只用于观看，不参与接触。

## 环境

使用 Python 3.11+，在仓库根目录安装依赖：

```bash
python3 -m venv .venv-mujoco
source .venv-mujoco/bin/activate
python -m pip install -r dexhand_description/mjcf/v3_2/requirements.txt
```

已生成模型和对照 URDF 随代码提供；查看、抓取及 `validate_mjcf.py` 不需要 ROS。交互查看器需要图形桌面；macOS 使用 `mjpython` 运行交互 viewer。输出数据默认在源码旁，可通过抓取入口的 `--out` 指定可写目录。

## 生成

在仓库 `src/ros2_botyard` 下：

```bash
# 仅重新从 xacro 生成模型时需要 ROS 2；先 source 本机 ROS 2 环境
# 例如：source /opt/ros/jazzy/setup.bash
python dexhand_description/mjcf/v3_2/generate_mjcf.py
python dexhand_description/mjcf/v3_2/validate_mjcf.py
```

`generate_mjcf.py` 会重写 `urdf/left_dexhand.urdf`、`urdf/right_dexhand.urdf`、`left_dexhand.xml`、`right_dexhand.xml`、`scene_left.xml`、`scene_right.xml`。网格写成 `meshdir="../../meshes"`，因此源码树和 `share/dexhand_description/` 安装树用的是同一相对路径，不会读到 `mjcf/meshes` 里的旧网格。右手手掌和拇指使用 `meshes/rh/`。

## 查看

```bash
python -m mujoco.viewer --mjcf=dexhand_description/mjcf/v3_2/scene_left.xml
python -m mujoco.viewer --mjcf=dexhand_description/mjcf/v3_2/scene_right.xml
```

在查看器的 Control 面板里拖动执行器滑块。`FFJ1` 等从动关节没有滑块，会跟随对应的 `J2`。

## 尚未确认、因此没有写进模型的量

- 真实腱路、滑轮半径、绳刚度、阻尼和回差。旧 MJCF 里 `J1` 对 `J2` 的多项式，以及已经不存在的 `FAJ2` 连杆耦合，都没有搬过来。
- 拇指四个关节在 URDF 和关节控制器里都是独立指令。实物拇指是否还有额外腱耦合，仓库里没有给出，模型没有猜测。
- 四指除末节 1:1 以外，`J4/J3/J2` 是否在绳路上进一步耦合，同样没有资料。模型只跟随当前 URDF 和 ros2_control 指令接口。
- 指尖三维力和触觉阵列的标定、安装位姿和量程。
- `joint_effort=10` 在 xacro 里没有写明是关节力矩还是驱动器内部单位。执行器饱和直接使用了这个数。
- STL 凸包会比真实零件更“胖”。相邻排除只覆盖运动链距离 1，以及限位采样中距离 2 的穿透；没有对全部自碰撞做标定。
