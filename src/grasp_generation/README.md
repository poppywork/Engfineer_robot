# GraspGenX 抓取生成

默认无界面。夹爪参数由用户通过 NVIDIA [GraspGenX 官方 Viser 向导](https://github.com/NVlabs/GraspGenX/blob/main/scripts/gripper_config_wizard.py) 保存。脚本保留官方代码，wizard_local.py 限制服务器只监听本机，并仅给主动关节显示滑块。从动夹指遵循 URDF 的 mimic 关系。

## 一次性配置夹爪

在工作区根目录运行

```bash
cd /home/zrk/work/Engfineer_robot
bash src/grasp_generation/scripts/configure_gripper.sh
```

打开 http://127.0.0.1:8081 。若端口被占用，以终端显示的端口为准。可在命令末尾加上其他端口号。独立夹爪文件位于 `src/description/urdf/engineer_gripper/gripper.urdf`，包含 link_6 和两个夹指。长度单位均为米。

1. 检查坐标轴。+Z 从掌部朝向指尖，+X 沿夹指开合方向。方向正确即可点击 Confirm Alignment。
2. 确认全开。joint_gripper_up 的模型上限为 0，另一个手指自动联动。
3. 调整蓝色框，贴合全开时两指之间能接触目标的空间。自动估算可能包含指根，应根据实际接触面调整。框中心也将作为规划工具中心 TCP。
4. 确认闭合。模型下限为 -0.03，对应单指行程 30 mm，两个指尖之间仍可能有间隙。点击 Set Close Config & Show Half-Open，按半开时的实际内侧空间调整橙色框。
5. 播放开合动画，核对两组框的位置和大小。
6. 选择 parallel_2f。仅当绕局部 Z 轴旋转 180 度仍可等效抓取时勾选 symmetric。点击 Confirm and Save Config。终端显示 Config saved 后可按 Ctrl+C 关闭向导。

两个节点共同读取 `src/grasp_generation/assets/x_grippers/engineer_gripper/config.json`。首次启动时如缺文件会等待。已加载后重新保存需要重启两个节点，无需重新编译。向导缺少四款参考夹爪时会跳过并排对比，本机夹爪仍可配置。

## 启动

当前工作区已编译。以后修改源代码后可以重新编译并测试。

```bash
cd /home/zrk/work/Engfineer_robot
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select rm_description grasp_generation motion_planning
source install/setup.bash
colcon test --packages-select grasp_generation motion_planning
colcon test-result --verbose
```

终端一启动已有的相机与分割节点

```bash
cd /home/zrk/work/Engfineer_robot
source install/setup.bash
ros2 launch yolo inference.launch.py
```

终端二同时启动抓取与规划

```bash
cd /home/zrk/work/Engfineer_robot
source install/setup.bash
ros2 launch motion_planning grasp_pipeline.launch.py
```

如只要抓取位姿，单独运行 `ros2 launch grasp_generation grasp_generation.launch.py`。可用 `gripper_config:=/绝对路径/config.json` 指定配置。整套启动和单包启动二选一，避免重复推理。

## 接口

输入为米制的 `/yolo/target_cloud`（PointCloud2，至少 64 个有效点）。使用 Viser 的全开和半开包围盒及指尖深度作为 GraspGenX 条件。默认采样 200 次，检查有效刚体变换，按置信度降序排列。有点云时间戳对应的基座 TF 且夹爪对称时，将局部 Y 轴朝下的姿态绕局部 Z 轴旋转 180 度。再检查全开抓取框内的目标点数量，至少保留 5 点。参数见 config/node.yaml。没有环境或目标物表面避碰。点数检查只能确认目标进入夹指空间。

| 输出 | 类型 | 含义 |
| --- | --- | --- |
| /grasp/raw_poses | PoseArray | 有效原始候选，坐标原点为对齐后的夹爪基准 |
| /grasp/filtered_poses | PoseArray | 过滤后的 TCP 抓取位姿，规划器输入 |
| /grasp/scores | Float32MultiArray | 与过滤结果同序，分数越高越优先 |
| /grasp/best_pose | PoseStamped | 最高分 TCP，未验证可达性 |
| /grasp/markers | MarkerArray | 有 RViz 订阅时显示前十个接近方向 |

位姿沿用点云的坐标系和时间戳。无结果时发布空数组，跳过最佳位姿。缺少相机 TF 时仍可观察相机坐标下的抓取结果，规划节点会等待有效输入。

## 本机依赖

通过 REALMAN_WS 引用已有工作区，默认为 `/home/zrk/work/realman_zx_x86_ws`。使用其 .runtime/x86/main/bin/python、third_party/graspgenx 和 assets/models/graspgenx_model_v6 下的 gen、dis 权重。可通过 GRASPGENX_CHECKPOINT_DIR 指定兼容的模型目录。未复制运行环境及模型，移动或删除参考工作区会影响运行。使用新终端，仅加载本工作区的 install/setup.bash，避免同名 ROS 包冲突。
