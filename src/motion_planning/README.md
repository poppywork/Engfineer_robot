# cuRobo 两段抓取规划

[夹爪配置、编译及联合启动说明](../grasp_generation/README.md)

仅输出轨迹，不连接控制器，不驱动夹爪。只检查机器人自身的碰撞。桌面、目标、周围物体和人员均未建模。碰撞球是对 STL 的近似，实机使用前需独立复核模型、标定、轨迹和现场条件。

## 单独启动

```bash
cd /home/zrk/work/Engfineer_robot
source install/setup.bash
ros2 launch motion_planning motion_planning.launch.py
```

基于参考工作区 .runtime/x86/vendor/curobo-v0.9.0 的 MotionPlanner 快速配置。默认启用 CUDA Graph，16 个 IK 种子、4 个轨迹优化种子。预热期间等待终端显示“cuRobo 就绪”。

## 输入要求

- /joint_states 使用 sensor_msgs/JointState，包含 joint_1 到 joint_6 的完整位置，单位弧度。按名字排序，要求持续更新，默认超过 1 秒视为过期。起点取当前反馈。若规划期间关节偏移超过 0.01 rad，丢弃本次轨迹。
- /grasp/filtered_poses 使用 geometry_msgs/PoseArray。每个目标是夹指间 TCP 的位姿，按评分降序。若消息坐标系不是 base_link，需要 TF 能在拍摄时间将其转换到 base_link。必须使用当前机器人真实标定，不能套用参考机器人的手眼矩阵。
- 夹爪使用和生成节点相同的向导配置。工具变换为 inverse(base_rotation) 乘以 fingertip 平移，指爪以向导的全开位置固定。规划只含机械臂六轴。

## 规划流程

按顺序尝试前 10 个候选。沿抓取目标局部 -Z 后退 0.08 米创建预抓取位姿，规划当前关节到预抓取的轨迹。再用 cuRobo linear_motion 沿局部 +Z 直插，不添加抬升、放置、返回动作。后退距离、候选数和超时可在 config/node.yaml 调整。

两段求解成功后，检查连接点和关节限位。以最大关节步长 0.01 rad 加密复检自碰撞和正运动学。直插段端点、横向偏差、回退及越界容差为 2 mm，姿态容差 0.02 rad。拼接去掉重复连接点，按速度及加速度限值统一调整时间间隔。模型采用原 URDF 的速度限值和 6 rad/s² 的规划加速度上限，后者需与实机核对。任一阶段失败均不发布该候选的轨迹。

| 输出 | 类型 | 含义 |
| --- | --- | --- |
| /planning/pregrasp_pose | PoseStamped | base_link 下的预抓取 TCP |
| /planning/grasp_pose | PoseStamped | 实际通过规划的抓取 TCP |
| /planning/approach_trajectory | JointTrajectory | 当前关节到预抓取 |
| /planning/insertion_trajectory | JointTrajectory | 预抓取到最终抓取 |
| /planning/trajectory | JointTrajectory | 两段合并，每点含关节位置与相对时间 |

## 排查输入

```bash
ros2 topic hz /joint_states
ros2 run tf2_ros tf2_echo base_link camera_color_optical_frame
ros2 topic hz /grasp/filtered_poses
ros2 topic echo /planning/grasp_pose --once
```

## 碰撞球和规划模型

`config/engineer_robot.yaml` 中的 URDF 和碰撞球路径都相对于 `rm_description` 包的共享目录。规划节点启动时读取 `urdf/engineer_camera.urdf` 和 `config/engineer_camera_96.yml`，在临时目录生成六轴模型，固定全开夹指并附加 TCP。预抓取、直插和轨迹加密复检都使用同一组球。直接相连的父子部件互相忽略；`engineer_robot.yaml` 的 `self_collision_ignore` 还可追加忽略对，当前额外忽略 `link_2 ↔ link_4`。相机固定在 `link_4` 上，仍检查它与其余部件的碰撞。

碰撞球数量以 `config/engineer_camera_96.yml` 为准，其中相机 3 个。模型不包含左右储物架。若实机装有储物架，需要另行建模。相机安装位姿采用 URDF 估计值，夹指闭合状态不在规划范围内。简化后的部分球会超出网格，可能排除可行姿态。修改球配置后需重启规划节点，非符号链接安装还需重新编译 `rm_description`。

旧版 `config/engineer.urdf`、`config/collision_spheres.yaml` 不再参与规划。请勿用旧版 `scripts/build_robot.py` 重新生成当前规划配置，它面向带储物架的旧模型，会覆盖 `engineer_robot.yaml`。
