# Isaac 机械臂桌面仿真

Engineer 六轴机械臂的底座独立落地。沿基座 +X 方向正前方放一张高 25 cm、桌面 15 × 42 cm 的桌子。桌面上两件能量单元均直立放置：零位相机画面左侧的 `EnergyUnit2`（Y = +11 cm）和右侧的 `EnergyUnit`（Y = −14 cm），初始中心间距 25 cm。两件均使用黑色端盖、底座和纵筋，筒壁为暖白色。机械臂和夹爪复用本工作区的 `rm_description` 模型。

桌子中心距基座原点 40.5 cm，桌子近沿与底座前缘相隔 3.65 cm。基座 STL 的最低点在 `base_link` 原点下方约 40.797 mm，因此原点的世界高度设为 40.797 mm。桌子中心位于世界坐标 XY 原点，桌面高度为 `table_size[2]`。

场景组织和本地进程通信参考 `isaac-bag-sim`；机械臂接口参考 `EnginerrUp` 的 `rm_hardware/engineer_driver.hpp`。Isaac 与 ROS 2 分进程运行，通过仅本用户可访问的 Unix socket 交换数据，兼容本机 Isaac Python 3.12 与 ROS 2 Humble Python 3.10。

## 手动抓取工作台

在当前工作区根目录运行。启动器同时打开 Isaac 和 grasp_control 的 RViz2 面板，运动命令只发给仿真控制器。使用独立 ROS 域，避免和实机、其他仿真或同名 TF 混用。

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to isaac_sim_world
source install/setup.bash
export ROS_DOMAIN_ID=181 ROS_LOCALHOST_ONLY=1
ros2 launch isaac_sim_world workcell.launch.py
```

工作台的 RViz 使用 NVIDIA 显卡渲染实时点云。启动时依次预热 YOLO、GraspGenX 和 cuRobo，面板显示各项进度，预览和点云在相机上线后持续更新。预热使用空白图像、合成点云和规划器自带的预热功能，不下发动作、不创建抓取轮次。三个模型均完成预热且相机和关节反馈上线后，面板显示绿色“系统就绪”，可以点击“回到初始位姿”。预热失败时按钮保持锁定，按面板提示排查后重新启动工作台。

- **回到初始位姿** 打开夹爪，将六轴目标设为 0。关节反馈连续稳定 0.2 秒、各轴误差小于 0.003 rad、夹爪张开后才可识别。
- **识别分割** 每轮从一帧同步 RGB-D 选择一个目标。原图未检出时，工作台将彩色图顺时针转 90° 再识别，将掩码转回原图坐标。去除自身点云并用拍摄时刻 TF 配准后，运行 GraspGenX。当前两件都为直立件，拟合腰部后侧向夹持；代码仍保留横躺件的识别分支。金色为选中候选，可用滑块切换。左图和“实时相机点云”持续更新，右图、目标点云和候选保留本轮数据。
- **轨迹规划与执行** 优先尝试选中候选，失败后按评分尝试其他候选。cuRoboV2-Fast 预先规划接近、沿工具 Z 方向直插 80 mm 以及关节空间回零。确认双指接触后直接保持夹紧回零，稳定到位后张爪。零位下方没有放置工位，释放后能量单元会在重力作用下掉落。重新启动仿真可恢复桌上的初始目标。
- **保存本轮** 导出图像、点云、抓取姿态、轨迹和状态。仿真轨迹的 `return_positions` 和 `return_dt_ns` 记录回程。每轮只能执行一次。归零会清空当前候选，请先保存。

手动工作台使用 `config/world.json` 的 `return_grasp_depth`，把腰部中心放在距夹爪安装面 125 mm 的位置。这个位置比独立抬升演示的 140 mm 更靠近夹爪根部，松爪时顶盖能避开指尖。规划仍使用向导标定的 117 mm 工具中心点，生成目标时补偿 8 mm 的差值。

仿真相机在 `link_4` 上使用底座、立柱和托板组成的支架。相机中心沿局部 X 从 50 mm 抬到 150 mm，零位俯视约 17.8°。支架是可视模型，没有额外质量或碰撞球。USD、仿真 TF、RViz 和规划器使用相同相机外参。实机描述和标定文件未改动。

点云按采集时的关节反馈计算碰撞球（数量见 `description/config/engineer_camera_96.yml`）在相机系的位置，仅在点云处理中将各球半径增加 10 mm，删除球内及边界上的点。原始深度仍发布到 `/camera/depth/aligned`。实时点云话题为 `/grasp_control/live_cloud`，每三行三列取一个像素供显示，识别使用完整分辨率。规划使用原始半径，仅检查自碰撞，不加载环境模型，不做桌面复检。PhysX 的实际碰撞和重力保持开启。

只显示工作台可加 `headless:=true`，仍需 RTX 渲染。无 RViz 调试可再加 `rviz:=false`。先等待 `/grasp_control/status` 的 `system_ready` 为 true，再按顺序调用 `/grasp_control/home`、`/grasp_control/recognize`、`/grasp_control/plan` 三个 Trigger 服务。每步返回接受请求后，等待 `busy` 为 false 并确认结果，再进行下一步。若 `warmup_failed` 为 true，可从 `status` 查看错误。

## 独立自动抬升演示

在工作区根目录执行。需要原有 Isaac 运行环境、YOLO 的 `energy_best.pt` 和 `~/.local/share/energy-lora`，以及 [GraspGenX](../grasp_generation/README.md) 和 [cuRobo](../motion_planning/README.md) 的本地环境。启动器只运行仿真，不启动串口或实机相机。建议用独立 ROS 域，避免和其他相机、TF 或控制节点重名。

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to isaac_sim_world
source install/setup.bash
export ROS_DOMAIN_ID=178 ROS_LOCALHOST_ONLY=1
ros2 launch isaac_sim_world auto_pick.launch.py
```

启动后保持初始姿态拍摄一次，识别通过后自动接近、直插、夹紧、抬高并保持。首次 cuRobo 预热可能需要一分钟。终端查找 `VISION_PICK_RESULT`，要求双指持续接触，抬高至少 10 cm 并保持 1.5 秒。结束后默认保留场景和夹持状态。关闭窗口或按 Ctrl+C 退出。无窗口联调仍需要 RTX 渲染，可保存结果后自动关闭。

```bash
ros2 launch isaac_sim_world auto_pick.launch.py headless:=true exit_on_done:=true \
  output_dir:="$PWD/.runtime/vision_pick"
```

输出目录包含 `rgbd.npz`、`segmentation.png`、`target_cloud.ply`、`result.json`，重复运行会覆盖同名文件。调整物体位置时，复制 `config/world.json`，修改副本的 `energyunit_xy`，用 `config:=/绝对路径/world.json` 启动。自动规划不读取该字段。

- 使用与工作台相同的仿真支架和俯视角，不能代替实机标定。
- 相机按需取帧。冻结同一物理步，在 RTX 视口同步获取 640 × 480 的彩色图和光轴深度，主视口保持原视角。光学系为 `camera_color_optical_frame`，焦距 360 px，主点 (319.5, 239.5)，深度为米。参考 isaac-bag-sim 的相机安装和视口采集，深度直接来自渲染器，未模拟双目匹配误差。
- `/isaac_sim/segment` 服务使用 `grasp_control/srv/Segment`。每次请求发布同一时间戳的 `/camera/color/image_raw`、`/camera/depth/aligned`、`/camera/color/camera_info` 和 `/yolo/mask`。自动抓取节点同时发布 `/yolo/target_cloud` 和 `/yolo/segmentation`。两者均为单帧，需提前订阅。
- 使用抓取工作台的 YOLO 分割和点云处理，通过拍摄时刻的 TF 还原基座坐标。针对直立能量单元拟合顶盖圆弧、校验腰部半径。按 GraspGenX 评分筛选侧向候选，利用腰部对称性转向机械臂，在腰部中心水平夹持。补偿向导 TCP 117 mm 与实际接触区 140 mm 的差值。
- cuRobo 规划接近和直插，抬升采用连续逆解。发运动命令前仅复检自碰撞，夹爪模型按张开状态计算。识别或规划失败时停止，不回退到已知位置演示。物体真实位置仅用于评估抬升。

## 已知位置演示

在 `Engfineer_robot` 根目录执行：

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to isaac_sim_world
source install/setup.bash
ros2 launch isaac_sim_world world.launch.py demo:=true
```

加上 `demo:=true` 后，夹爪从能量单元侧面向前伸入 70 mm，沿 Y 方向夹住中段，抬高约 16 cm 并保持 1.5 秒。随后机械臂把零件放低至距桌面约 8 mm，张爪并水平撤回。左键拖动环绕视角，滚轮缩放。关闭窗口会结束本次 ROS 桥接进程。

## 能量单元

两件是独立的动态刚体。`config/world.json` 中 `energyunit_xy` 和 `energyunit2_xy` 分别控制两个直立件，省略后者可恢复单件场景。工作台每次抓取一个目标，回零松爪后再次点击识别。独立抬升和已知位置演示针对 `EnergyUnit`。

仿真加载 `assets/energyunit.stl`。该网格从 `assets/energyunit.SLDPRT` 的实体显示数据提取，保留外壳和内腔，共 5060 个三角形。坐标单位为米，原模型绕 X 轴旋转 90° 后沿 Z 轴平移 −75 mm。原点位于零件半高处，几何高度 150 mm。修改 SolidWorks 原件后需重新导出网格。

顶部直径约 95 mm，超过夹爪约 90 mm 的开口，中段含凸筋约 65 mm。为保留侧向夹持空间，底部、中段和顶部分别使用凸包，三者共用一个动态刚体。质量、质心和惯量取自 CAD 记录，默认质量 303.59 g，质心在原点上方约 11.54 mm。可在 `config/world.json` 中调整 `energyunit_mass`（千克）以及 `energyunit_xy`、`energyunit2_xy`（世界坐标，米）。仿真根据网格底面计算初始高度，从桌面上方 3 mm 释放。

仅运行仿真，不需要编译、不需要 ROS：

```bash
python3 src/isaac_sim_world/scripts/world --demo
```

启动器自动复用 `~/.local/share/isaac-bag-demo/6.2/bin/python` 与原扩展缓存。其他安装位置可以设置：

```bash
export ISAAC_ENGINEER_PYTHON=/opt/isaacsim/python.sh
```

支持原来的 `ISAAC_BAG_ISAAC_PYTHON`、`ISAAC_BAG_RUNTIME` 和 `ISAAC_BAG_EXTENSIONS`。`ISAAC_ENGINEER_SOCKET` 可指定 socket，默认 `/tmp/isaac-engineer-用户ID.sock`；`ISAAC_ENGINEER_WORK_DIR` 可指定工作目录，默认本工作区 `.runtime/isaac_sim_world/`。

## 直接控制与现有规划器

```bash
ros2 launch isaac_sim_world world.launch.py
# 另一终端，加载 install/setup.bash 后：
ros2 service call /isaac_sim/pick std_srvs/srv/Trigger '{}'
ros2 topic echo /isaac_sim/status
```

`pick` 返回是否接受请求，实际结果看状态中的 `demo=passed/failed`、`error`、`report`。示例读取仿真中的零件位置并求解逆运动学，假定零件直立，该演示不调用视觉管线。夹持依靠碰撞和摩擦。机械臂撤回后可再次调用 `pick`。

| 接口 | 类型 | 含义 |
| --- | --- | --- |
| `/isaac_sim/joint_trajectory` | `trajectory_msgs/JointTrajectory` | 六轴轨迹，按关节名排序、按时间插值执行 |
| `/isaac_sim/close_gripper` | `std_msgs/Bool` | `true` 闭爪，`false` 张爪 |
| `/isaac_sim/pick` | `std_srvs/Trigger` | 启动一次已知位置抓取演示 |
| `/isaac_sim/stop` | `std_srvs/Trigger` | 停止演示或轨迹，保持实测位置 |
| `/joint_states` | `sensor_msgs/JointState` | 来自物理仿真的关节位置、机械臂速度 |
| `/clock` | `rosgraph_msgs/Clock` | 仿真时间 |
| `/isaac_sim/status` | `std_msgs/String` | `units` 分别记录 `EnergyUnit` 与 `EnergyUnit2` 的位置、轴向和夹指接触。原有 `object_position` 和 `contacts` 指 `EnergyUnit` |

轨迹包含 `joint_1` 到 `joint_6`，单位弧度；每点必须有六个位置，`time_from_start` 从大于零开始严格递增，header 时间戳设为零。检查关节位置及分段速度限值。张闭爪位置分别为 `0`、`-0.03 m`。从动指按相反方向驱动。

本工作区的规划器可将输出直接送入仿真：

```bash
ros2 launch isaac_sim_world world.launch.py trajectory_topic:=/planning/trajectory
```

规划器仅输出预抓取和直插两段，闭爪、抬升仍需由任务程序编排。自带演示和外部轨迹共用控制权，演示运行时拒绝外部命令。停止后可接管。当前未接入视觉抓取工作台的执行按钮。

## 复用 EnginerrUp 原控制器

先将两个原包编译到**当前**工作区；不修改、不要求完整编译 EnginerrUp：

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install \
  --base-paths src \
    ../EnginerrUp/src/rm_communication/bubble_interface/rmctrl_msgs \
    ../EnginerrUp/src/rm_plugin/rm_hardware \
  --packages-select rmctrl_msgs rm_hardware isaac_sim_world
source install/setup.bash
ros2 launch isaac_sim_world ros2_control.launch.py
# 另一个终端，同样加载 install/setup.bash，通过原控制链运行抓取示例：
ros2 run isaac_sim_world pick
```

启动器等物理世界就绪，再加载原 `arm_hardware/ArmHardwareInterface` 和标准的 `arm_controller`、`gripper_controller`、`joint_state_broadcaster`。可通过原 MoveIt 配置连接以下标准动作：

- `/arm_controller/follow_joint_trajectory`
- `/gripper_controller/follow_joint_trajectory`

MCU 模式订阅原 `/joint_cmd_from_moveit2`，发布原 `/joint_state_sub_from_mcu`。位置回传取物理实测值；使能反馈 `auto_state=1`，自主序列模式 `arm_ctrl_mode=0`。原驱动在激活时读当前位置作为初始命令。此模式的 `/joint_states` 由标准 broadcaster 独占发布，自带 `pick` 服务关闭，运动由原控制器负责。不要同时启动原串口通信节点或另一套 controller_manager。

原驱动的命令映射为 `[+, -, -, +, +, -]`，反馈位置映射为 `[-, -, -, -, +, +]`，仿真分别适配。夹爪协议注释写成了 `0关1开`，但 SRDF 配置为 `0张开/-0.03闭合`，原硬件插件将 `-0.03` 编码为 `1`；因此虚拟 MCU 按实际控制链采用 **`0张开、1闭合`**，回传状态同样如此。

## 配置与验证

场景尺寸、物体、初始姿态与 TCP 偏移集中在 `config/world.json`；可用 `config:=/绝对路径/world.json` 指定。TCP 相对 `link_6` 默认沿 Z 偏移 140 mm，位于夹指接触区。它是本抓取演示的工具点；接入已有规划器时需让规划器采用同一工具定义。独立 world.launch.py 默认关闭相机，自动抓取入口会开启它。

```bash
# 无窗口物理检查：失败返回非零，成功生成报告。
python3 src/isaac_sim_world/scripts/world --headless --smoke \
  --report "$PWD/.runtime/isaac_sim_world/energyunit_report.json"

# 可选导出初始 USD 世界，便于在 Isaac 中检查。
python3 src/isaac_sim_world/scripts/world --demo \
  --export-stage "$PWD/.runtime/isaac_sim_world/world.usda"

colcon test --packages-select isaac_sim_world
colcon test-result --test-result-base build/isaac_sim_world --verbose
```

物理检查要求机械臂到位误差小于 0.035 rad，能量单元持续抬高至少 10 cm，保持阶段双指接触至少 0.5 秒。撤回后检查两指已脱离、零件底面投影在桌内、中心高度与初始值相差小于 5 mm。报告中的最终位置字段为 `final_object_position`。底座与桌子之间启用碰撞。机械臂保留自碰撞，仅对两个夹指之间重叠的 CAD 碰撞包络做额外过滤。物理步长为 1/240 秒，使用 CPU PhysX，GUI 使用 NVIDIA 渲染。

驱动刚度、摩擦及凸包碰撞是仿真近似，尚未按实物标定。运动规划没有场景避障，外部轨迹需自行考虑环境碰撞。API 参考：[NVIDIA 接触报告](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/extensions/runtime/source/omni.physx/docs/dev_guide/contact_reports.html)。
