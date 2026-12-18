# RViz2 抓取工作台

仿真模式请使用 [Isaac 手动抓取工作台](../isaac_sim_world/README.md)，支持实时点云、六轴归零和规划后执行。以下命令保留实机相机预览与规划功能，不下发运动指令。

在工作空间根目录运行。使用奥比中光相机、现有 YOLO 权重、GraspGenX 和 cuRobo，不需要额外启动原来的连续推理节点。请先关闭其他占用相机的应用。

```bash
cd ~/work/Engfineer_robot
source install/setup.bash
ros2 launch grasp_control bringup.launch.py
```

关闭 RViz2 会结束本次启动的相机和调控节点。保持原来的 `ros2 launch yolo inference.launch.py` 和两个独立功能包的用法不变。

## 操作

1. 预览区左侧持续显示相机画面。看到“在线”后，点击 **识别分割**。每次接受的点击增加一轮，处理期间按钮锁定。系统等待下一对匹配的 RGB-D 帧，执行一次分割，选择置信度最高的实例，提取点云并生成抓取。首次推理需要加载模型。
2. 右侧分割图、点云、候选和夹爪随本轮冻结。模型分数由高到低排列。拖动滑块可逐一查看。金色为当前抓取，蓝色为其他高分候选的接近方向，青色球为工具中心，青框为全开夹持区域。用 **目标特写** 放大或取消勾选 **夹爪模型** 查看内部点云。
3. 点击 **轨迹规划** 优先尝试当前候选，再按评分顺序补足最多 10 个候选。首次使用时加载、预热 cuRobo。采用真实关节反馈作为起点，先到预抓取，再沿工具局部 +Z 直插 80 mm。成功时切换到通过规划的候选。重新规划或切换候选会使旧轨迹失效。蓝色和青色的路径分别表示接近和直插。
4. 点击 **轨迹预览** 按轨迹时间播放六轴模型。预览结束后恢复关节反馈或示意姿态。仅做自碰撞检查，没有环境避障及真机执行接口。
5. 点击 **保存本轮**。即使没有目标、没有规划或规划失败也能保存已采集的帧。没有相机帧时不能保存。面板底部显示目录名，悬停可查看完整路径。**清空显示** 不会删除已保存文件，也不增加轮次。开始新一轮前请先保存要保留的数据。

## 坐标与实机条件

- 输入为真实的 `/joint_states`（joint_1 至 joint_6，弧度，默认 1 秒时效）以及拍摄时刻从 `camera_color_optical_frame` 到 `base_link` 的 TF。使用当前设备的标定。补齐标定后重新识别。
- 缺少关节反馈时机械臂为示意姿态。没有手眼 TF 时，点云与抓取放在标有 CAMERA / UNREGISTERED 的独立区域。两者之间的相对关系仍是实际计算结果，与机械臂之间的相对位置没有物理意义。该显示偏移不写入 TF 或导出文件，也不能用于规划。
- 机械臂模型来自 rm_description 的 arm.xacro 和 gripper.xacro。仅显示用的关节话题为 `/grasp_control/display_joints`，TF 子树使用 gc_model 前缀，不会发布到真实 /joint_states。
- 夹爪配置来自 [Viser 向导](../grasp_generation/README.md)，每次识别重新读取，后续环节使用本轮副本。规划和推理复用本机 realman_zx_x86_ws 的运行环境。相机和模型分别沿用 yolo、grasp_generation、motion_planning 的 YAML 参数。

## 数据

默认目录为工作空间的 `data/grasp_records/年月日_时分秒_round_001/`。轮次在每次启动后从 001 开始。重复保存用 _v02 等后缀，不覆盖之前的文件。写完全部文件后才把临时目录改名为正式目录。

| 文件 | 数据说明 |
| --- | --- |
| rgb.png、mask.png、segmentation.png | 原始彩色图、二值掩码和本轮叠加图 |
| depth.npy、masked_depth.npy | 对齐深度和目标深度，float32，米 |
| target_cloud.ply | 相机光学坐标系彩色点云，米 |
| camera_info.json、gripper_config.json | 内参、畸变及本轮夹爪配置 |
| raw_grasps.json、filtered_grasps.json | 相机系下的 4×4 位姿及分数，分别使用夹爪基准和 TCP 作为原点 |
| best_grasp.json | 最高分 TCP，无候选时为 null |
| transforms.json、joint_states.json | 拍摄时刻的基座变换和关节反馈、规划起点，缺失项为 null |
| trajectory.json | 仅规划成功时写入，含基座系预抓取、最终抓取、实际候选序号、两段及合并轨迹，时间间隔 dt_ns 单位为纳秒 |
| metadata.json | 帧时间戳、轮次、模型、识别分数、当前候选序号、数量、耗时及处理结果 |

## 调试和回放

启动参数可指定 `save_root:=/绝对路径`、`gripper_config:=/绝对路径/config.json`、`rviz:=false` 或 `source:=/绝对路径/frame.npz`。回放文件使用 yolo 同样的 bgr、depth_m、intrinsics 和可选 distortion。回放标识会显示在面板中。

服务 `/grasp_control/recognize`、`plan`、`preview`、`save`、`clear` 使用 std_srvs/srv/Trigger，返回任务是否被接受。完成状态看 `/grasp_control/status` 的 busy、stage、id、status 和 path。冻结的真实点云使用 `/grasp_control/target_cloud`。显示用话题位于 `/grasp_control/view/`。

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to grasp_control
source install/setup.bash
colcon test --packages-select grasp_control
colcon test-result --verbose
```
