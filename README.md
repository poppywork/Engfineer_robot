# Engineer 六轴机械臂抓取系统

本仓库用 ROS 2 Humble 把一台 Engineer 六轴机械臂、双指夹爪和 RGB-D 相机组织成一套
“感知 → 抓取生成 → 运动规划 → 可视化总控 → 仿真执行 → 数据与模型迭代”的抓取系统。

> **运行边界**
>
> - **实机模式只做预览、识别、规划和数据保存，不下发运动指令**。实机执行接口尚未接入本仓库。
> - **Isaac 模式是当前唯一完整的自动抓取执行闭环**，运动命令只发给虚拟控制器。
> - 规划器只检查机器人自碰撞，不检查桌面、目标物、周围环境或人的碰撞。
> - 仿真中的手眼外参、物体位置、碰撞和摩擦均为近似，不能代替实机标定与现场复核。

## 1. 系统总框架

### 1.1 分层

| 层 | 组成 | 职责 |
| --- | --- | --- |
| 输入 | 实机 Orbbec、Isaac RTX 相机、回放 `.npz`；单帧 Bag 用于离线训练 | 提供同一时刻的彩色图、对齐深度、内参和相机坐标 |
| 感知 | `yolo` | 实例分割、目标筛选、RGB-D 反投影、目标点云清洗 |
| 抓取生成 | `grasp_generation` | 用 GraspGenX 生成 6-DoF 候选，验证、排序并转换为 TCP 抓取 |
| 运动规划 | `motion_planning` | 用 cuRobo 从当前关节规划到预抓取，再沿工具轴直插 |
| 总控与可视化 | `grasp_control` | RViz2 面板、服务接口、单帧快照、状态机和结果导出 |
| 仿真与执行 | `isaac_sim_world` | Isaac Sim/PhysX 场景、虚拟控制器、相机和仿真侧任务编排 |
| 数据闭环 | `data_recorder`、`graspgenx_training`、`yolo` 训练脚本 | 采帧、自动预筛、人工复核、LoRA 微调和模型导出 |
| 共享描述 | `rm_description` | URDF、夹爪网格、手眼初值、碰撞球和 RViz 配置 |

### 1.2 总架构图

```text
             实机 Orbbec RGB-D  /  Isaac RTX RGB-D  /  RGB-D 回放
                                  │
                                  ▼
                    yolo：RGB-D 感知与目标点云
          YOLO26x-seg + LoRA → 最高分实例 → 掩码与深度 → 去噪点云
                                  │
                                  ▼
                  grasp_generation：GraspGenX
           点云 + 夹爪全开/半开框 → 候选位姿 + 评分 → 过滤 → TCP
                                  │
                                  ▼
                     motion_planning：cuRobo
              当前关节 → 预抓取（沿 -Z 后退 8 cm）→ 直插（沿 +Z 8 cm）
                                  │
                                  ▼
                  grasp_control：RViz2 抓取工作台 + 协调状态机
                    ┌─────────────┴─────────────┐
                    │ 实机模式                   │ Isaac 模式
                    │ 本地预览、规划、保存        │ Workcell 适配器
                    │ 无 home、无执行             │ /isaac_sim/joint_trajectory
                    └─────────────┬──────────────┘
                                  ▼
                        isaac_sim_world：PhysX
              张开 → 回零 → 接近 → 直插 → 闭合 → 双指接触 → 夹紧回零 → 松爪

离线数据闭环（推理权重不会自动替换）：

  data_recorder ──→ data/rosbags/frame_* ──→ graspgenx_training
                                               ├─ YOLO 分割 + GraspGenX 生成
                                               ├─ 碰撞/两点 IK 自动筛选
                                               ├─ 人工审核
                                               └─ 判别器 LoRA 微调 → 新权重

  YOLO 数据集 ──→ yolo LoRA 训练 ──→ 合并权重 ──→ models/energy_best.pt
```

独立节点管线和工作台不是同一条运行路径：独立管线用 `/yolo/target_cloud`、
`/grasp/filtered_poses`、`/planning/trajectory` 等话题串起来；`grasp_control` 和
`isaac_sim_world` 则直接导入 `Generator`、`process`、`Planner` 等对象，一次处理一轮快照。
两条路径使用同一套配置和算法。

### 1.3 运行模式

| 模式 | 启动入口 | 是否执行运动 |
| --- | --- | --- |
| 独立实时感知 | `ros2 launch yolo inference.launch.py` | 否 |
| 独立抓取与规划 | `ros2 launch motion_planning grasp_pipeline.launch.py` | 否，只发布轨迹和位姿 |
| 实机 RViz 工作台 | `ros2 launch grasp_control bringup.launch.py` | 否，只有预览、识别、规划、预览轨迹和保存 |
| **Isaac 仿真总控** | `ros2 launch isaac_sim_world workcell.launch.py` | 是，规划成功后自动执行 |
| Isaac 独立视觉抓取 | `ros2 launch isaac_sim_world auto_pick.launch.py` | 是，一次抬升演示 |
| Isaac 已知位置演示 | `ros2 launch isaac_sim_world world.launch.py demo:=true` | 是，不经过视觉管线 |
| 离线训练 | `ros2 run graspgenx_training workflow ...` | 否，不连相机、不发运动 |

### 1.4 主要数据接口

下表描述独立管线与仿真桥接的主要接口；`grasp_control` 和 `Workcell` 在进程内复用了其中的模型和算法。

| 阶段 | 输入 | 主要输出 |
| --- | --- | --- |
| 感知 | `/camera/color/image_raw`、`/camera/depth/aligned`、`/camera/color/camera_info` | `/yolo/mask`、`/yolo/masked_depth`、`/yolo/target_cloud`、`/yolo/segmentation` |
| 抓取生成 | `/yolo/target_cloud`、`/joint_states`、TF、夹爪配置 | `/grasp/raw_poses`、`/grasp/filtered_poses`、`/grasp/scores`、`/grasp/best_pose`、`/grasp/markers` |
| 运动规划 | `/joint_states`、`/grasp/filtered_poses` | `/planning/pregrasp_pose`、`/planning/grasp_pose`、`/planning/approach_trajectory`、`/planning/insertion_trajectory`、`/planning/trajectory` |
| RViz 总控 | 面板按钮、`/grasp_control/select`、服务和状态 | `/grasp_control/status`、`/grasp_control/overlay`、`/grasp_control/target_cloud`、`/grasp_control/view/*` |
| Isaac 执行 | `/isaac_sim/joint_trajectory`、`/isaac_sim/close_gripper` | `/joint_states`、`/clock`、`/isaac_sim/status` |

### 1.5 坐标系与单位

| 坐标系/量 | 约定 |
| --- | --- |
| `camera_color_optical_frame` | 相机光学系：X 向右、Y 向下、Z 向前；点云默认在这里 |
| `base_link` | 机械臂基座；规划输入的目标需要转换到这里 |
| `tcp_link` | 规划器工具中心，由夹爪向导的 `fingertip` 平移定义 |
| 夹爪基准 vs TCP | GraspGenX 原始位姿以向导的夹爪基准为原点；过滤后转换为 TCP 原点 |
| `world` | Isaac 场景的世界系；机械臂底座通过固定关节和 `base_position` 放置 |
| 显示用关节和 TF | RViz 模型使用 `/grasp_control/display_joints` 和 `gc_model/` 前缀，不写回真实关节 |
| 单位 | 长度米、角度弧度、深度米、时间秒（轨迹内部用纳秒记录 `dt_ns`） |

没有相机到基座的 TF 时，系统仍可显示相机系内的点云和候选，但会放到独立的
`CAMERA / UNREGISTERED` 展示区，且拒绝进入规划。这个展示偏移不写入 TF、不进入导出文件。
实机规划必须使用设备标定，不能套用仿真外参或参考机器人的手眼矩阵。

## 2. 各功能包的作用与主要方法/模型

### 2.1 `rm_description`（目录 `src/description`）

**作用**：全系统共享的机器人描述和标定载体，提供 Engineer 六轴、夹爪、相机支架和
碰撞模型；本身不运行推理，也不发布运动命令。

**主要内容**

- `urdf/engineer_camera.urdf`：六轴运动链、夹爪、相机固定关节和 `link_4` 上的相机安装关系。
- `urdf/engineer_gripper/gripper.urdf`：供 GraspGenX Viser 向导和夹爪配置使用。
- `config/engineer_camera_96.yml`：规划与仿真自过滤共用的 96 个碰撞球，其中相机 3 个。
- `config/handeye_urdf.yaml`：URDF 估算的手眼初值，仅用于离线模拟/补帧，不是实机标定结果。
- `meshes/`、`rviz/`、`launch/display.launch.xml`：模型网格和 RViz 显示。

**主要方法**：URDF 正运动学、固定关节/旋转关节定义、STL 网格与碰撞球近似；
下游的 cuRobo、Isaac、仿真自过滤和 RViz 都读取这里的同一套描述。

### 2.2 `yolo`

**作用**：RGB-D 感知入口。完成相机采集、实例分割、目标掩码到米制点云的转换、
目标点云清洗和离线数据集/权重训练。实时节点输出的话题都使用相机光学系。

**主要模型**

- 分割模型：YOLO26x-seg，权重 `src/yolo/models/energy_best.pt`，按置信度选择最高分的
  一个 `energy` 实例。默认 640 输入、阈值 0.5、`retina_masks=True`；无目标时输出空掩码。
- LoRA 微调：在 YOLO26x-seg 的第 8、10、13、16、19、22 层注入 stride=1 的逐点卷积
  低秩分支，rank 8、alpha 16，冻结骨干和特征融合层，只训练适配器和分割头；导出时
  合并为标准卷积，`models/energy_adapter.pt` 保存低秩分支。

**主要方法**

- `realtime_inference.Pipeline`：采集线程和推理线程分离；支持 Orbbec SDK、普通视频、
  图片和已对齐的 `.npz` 回放。
- `pointcloud.Calibration.rays` 和 `project`：用彩色内参及畸变生成射线，按对齐深度
  反投影；默认深度范围 0.15–6 m，掩码腐蚀 1 像素。
- `object_cloud_filter.filter_object_points`：在原始深度网格上用 20 近邻距离的
  median + MAD 判定离群点，结合 8 邻域深度连续性、连通分量小簇和远簇过滤；
  默认再确定性限制到 30000 点，少于 50 点输出空点云。
- 点云颜色使用 PCL 的 RGB 打包格式，点云坐标是相机系米制 XYZ。

**输入/输出**

- 输入：`/camera/color/image_raw`、`/camera/depth/aligned`、`/camera/color/camera_info`。
- 输出：`/yolo/mask`、`/yolo/masked_depth`、`/yolo/target_cloud`、
  `/yolo/segmentation`，以及工作台预览用的 `/grasp_control/live`。
- 离线训练入口：`python3 -m yolo.train_lora`、`run_lora.sh`；数据集生成见
  `src/yolo/README.md`。运行环境默认是 `~/.local/share/energy-lora`。

### 2.3 `data_recorder`

**作用**：不运行推理的单帧录制工具。把当前显示的 RGB-D 对保存为一个独立的
SQLite3 ROS 2 Bag，供离线回看、训练和补帧使用。

**主要方法**：PyQt5 预览、Orbbec SDK 帧同步和 D2C 对齐；`bag.write_frame` 用
`rosbag2_py.SequentialWriter` 写入 `/camera/color/image_raw`、`/camera/depth/aligned`、
`/camera/color/camera_info`；三条消息共用同一时间戳。写入先落在临时目录，完成后再
改名，避免出现半成品 Bag。

**交互**：运行 `ros2 run data_recorder bag_recorder`，按 **S** 保存当前帧，
按 **Q** 退出；帧过期或相机断线时暂停保存并重试。默认写入
`data/rosbags/frame_0001` 等目录。

### 2.4 `grasp_generation`

**作用**：点云到抓取候选。读取相机系目标点云和夹爪几何，调用 GraspGenX 生成
候选，按置信度排序、做刚体变换和夹持框检查，再把候选原点从夹爪基准转换到 TCP。

**主要模型**

- GraspGenX 生成/判别采样器 `GraspGenXSampler`，默认权重来自
  `GRASPGENX_CHECKPOINT_DIR` 指向的 GraspGenX v6 目录；日志中的默认配置包括
  PTv3 主干（`ptv3vanilla`）、`sweep_volume_v2` 夹爪编码和 DDPM 采样。
- 夹爪条件不是固定常量，而是 Viser 向导保存的 `sweep_volume`：全开框
  `extents/offset`、半开框 `extents2/offset2`、`fingertip`、`base_rotation` 和开合方向。

**主要方法**

- `Generator.infer`：一次采样默认 200 个候选，返回 4×4 刚体位姿和分数。
- `process`：检查有限值、旋转矩阵正交性和行列式；对称夹爪在需要时绕局部 Z 旋转
  180°，并检查夹持框内的目标点数量，至少保留 5 点；按分数稳定排序后输出 TCP。
- `base_from_cloud`：用拍摄时刻的 TF 把点云从相机系转换到 `base_link`；没有 TF 时
  规划环节会等待有效输入。
- `validate`：校验夹爪配置的开合方向、半开/全开框和 `fingertip`。

**接口**：输入 `/yolo/target_cloud`（至少 64 个有效点）；输出 `/grasp/raw_poses`、
`/grasp/filtered_poses`、`/grasp/scores`、`/grasp/best_pose` 和 RViz 用的
`/grasp/markers`。夹爪配置由 `src/grasp_generation/scripts/configure_gripper.sh`
启动的官方 Viser 向导生成，保存在
`src/grasp_generation/assets/x_grippers/engineer_gripper/config.json`。

**边界**：只在夹指空间内做点数存在性检查，不检查环境或目标物表面的避碰；
`best_pose` 也不代表可达。

### 2.5 `motion_planning`

**作用**：用 cuRobo 把抓取候选变成两段关节轨迹：当前关节到预抓取，以及预抓取到
最终抓取。只输出轨迹，不驱动夹爪，不连接真实控制器。

**主要模型/算法**

- cuRoboV2-Fast（默认从参考工作区的 `curobo-v0.9.0` 加载），启用 CUDA Graph，
  默认 16 个 IK 种子、4 个轨迹优化种子；IK 使用粒子 IK 和 LBFGS。
- 由 `rm_description` 的 `engineer_camera.urdf` 和 96 个碰撞球构建临时规划模型，
  固定全开夹爪并附加 `tcp_link`。
- 预抓取沿抓取位姿的局部 -Z 后退 0.08 m；直插用 cuRobo `linear_motion` 约束
  沿局部 +Z 运动 0.08 m。
- `Planner.certify` 以 0.01 rad 最大关节步长加密，重新计算正运动学并检查自碰撞；
  直插段还检查横向偏差、回退和姿态容差。
- `Planner.retime` 按 URDF 速度限制和规划加速度上限统一重排时间；`to_zero` 用于
  仿真中的关节空间回零。

**接口**：输入 `/joint_states` 和 `/grasp/filtered_poses`；输出
`/planning/pregrasp_pose`、`/planning/grasp_pose`、
`/planning/approach_trajectory`、`/planning/insertion_trajectory` 和合并后的
`/planning/trajectory`。默认最多尝试 10 个候选，按评分顺序。

**边界**：只有机器人自身碰撞，没有桌面/目标/环境模型；夹爪是固定全开近似。
实机使用前必须独立复核轨迹、标定和现场条件。

### 2.6 `grasp_control`

**作用**：RViz2 抓取工作台和在线协调器。它把相机、分割、抓取生成、规划和显示
组织成“一轮一快照”的交互流程，并负责把一轮的帧、候选、轨迹和元数据保存到磁盘。

**主要组成**

- `src/panel.cpp`：RViz2 插件面板，负责按钮、状态显示、预览图、候选滑块、
  图层开关和三个视角按钮；通过 `std_srvs/Trigger` 服务调用后端。
- `grasp_workcell.controller.Controller`：协调节点 `grasp_coordinator`。
  用一个单线程执行器接收 ROS 回调，用单工作线程执行 GPU/磁盘任务，避免阻塞状态
  服务；通过轮次编号、状态字段和 `busy/stage` 保证一次只有一个写者。
- `grasp_workcell.camera.Segmenter/Camera`：工作台相机节点；`Segment` 自定义服务
  返回同一帧的彩色图、深度、掩码、内参和置信度。实时推理节点和 Isaac 视觉节点
  共享这个实现。
- `grasp_workcell.records.Round`：一轮的全部数据；`ingest` 校验同帧一致性并投影点云，
  `export` 在临时目录写完后原子改名。即使没有目标、没有候选或规划失败，也可保存
  已采集的帧。
- `grasp_workcell.view.View`：发布点云、分割叠加图、抓取位姿、夹爪网格、
  候选箭头、规划路径和显示关节；没有手眼标定时使用独立展示区。

**使用的主要算法/模型**：直接复用 `yolo` 的 YOLO26x-seg 分割与点云清洗、
`grasp_generation` 的 GraspGenX 采样与过滤、`motion_planning` 的 cuRobo 规划，
本包自身不训练模型。后端任务包括：`generate()` 调用 GraspGenX、`prepare()` 构建并
预热 cuRobo、`plan_round()` 进行多候选规划、`select` 切换当前候选并清空旧轨迹。

**接口**：`/grasp_control/recognize|plan|preview|save|clear`（以及仿真模式增加的
`home`）；状态在 `/grasp_control/status`，冻结点云在
`/grasp_control/target_cloud`，显示层在 `/grasp_control/view/`，候选选择在
`/grasp_control/select`。

**边界**：实机 `bringup.launch.py` 不下发运动指令，也没有 `home` 服务；
`轨迹预览` 只驱动 RViz 模型。Isaac 的 `Workcell` 继承本包的 `Controller`，额外增加
`home`、预热、执行和回零逻辑。

### 2.7 `isaac_sim_world`

**作用**：Isaac Sim 中的 Engineer 桌面场景、物理/控制器桥接和仿真侧的视觉任务编排。
它既提供单次自动抓取，也提供 RViz2 工作台所需的执行适配器。

**主要模型/方法**

- `Scene`：从 URDF 网格和惯性参数创建六轴、双指夹爪、桌面、地面和两件能量单元；
  使用 PhysX 240 Hz、TGS 求解器、CPU 动力学和接触报告。能量单元按 CAD 的凸包分组
  碰撞，双指之间做 CAD 包络过滤。
- `Model`：URDF 正运动学、带关节限位的阻尼最小二乘 IK；用于已知位置演示和自动
  抬升中的连续逆解。`PickDemo` 用物理驱动执行接近、闭爪、抬升、保持、放下和撤回。
- `WristCamera`：在冻结的物理步通过 RTX 获取 640×480 同帧彩色和光轴深度，
  内参为焦距 360 px、主点 (319.5, 239.5)，坐标系为
  `camera_color_optical_frame`；`SelfFilter` 用拍摄时刻的关节和 96 个球过滤机器人
  自身点云。
- `Workcell`：`grasp_control` 的仿真适配器。启动时预热 YOLO、GraspGenX、cuRobo；
  等待相机和关节反馈；要求六轴归零且夹爪张开；识别后用 `fit_waist` 或 `fit_lying`
  拟合能量单元，`side_goals` 把 GraspGenX 候选限制到可夹持侧向并补偿 TCP 接触深度；
  规划成功后发布 `/isaac_sim/joint_trajectory`，闭爪、确认双指接触、夹紧回零、松爪。
- `auto_pick`：无 RViz 的一次性视觉抓取，使用 YOLO、GraspGenX、cuRobo 和连续 IK，
  检查双指接触、至少 10 cm 抬升和 1.5 s 保持，输出 `VISION_PICK_RESULT`。
- `controller` + `transport`：ROS 2 与 Isaac Python 之间的本机 Unix socket JSON 桥，
  把轨迹转换为关节目标，发布 `/joint_states`、`/clock` 和 `/isaac_sim/status`；
  可选 `mcu` 模式复用 EnginerrUp 的 `rm_hardware` 和标准 ros2_control 动作。

**主要接口**：`/isaac_sim/segment`（`grasp_control/srv/Segment`）、
`/isaac_sim/joint_trajectory`、`/isaac_sim/close_gripper`、`/isaac_sim/status`、
`/isaac_sim/pick`、`/isaac_sim/stop`；相机话题和 `/joint_states`、`/clock`。

**边界**：这里执行的是物理仿真；没有真实串口/真实电机命令。仿真外参和桌面参数
不能代替实机标定。关闭主 RViz 会结束整个 `workcell.launch.py`。

### 2.8 `graspgenx_training`

**作用**：离线抓取判别器数据闭环。读取单帧 Bag、模型和标定，不连接相机、不发布
运动命令；完成自动打标、人工审核、数据集导出和 GraspGenX 判别器微调。

**流程与主要方法**

1. **分割和补帧**：用 `yolo` 的配置和 `project()` 处理 RGB-D；对用户确认六轴零位的
   采集批次补齐 `/joint_states`、`/tf`、`/tf_static`，相机外参由 URDF 估算，记录
   `capture.json`，只用于离线模拟。
2. **候选生成**：调用 GraspGenX 生成候选，检查刚体矩阵、按分数排序、处理对称夹爪，
   保留相机系原始位姿和 TCP。
3. **自动筛选**：以全开夹爪网格表面采样的 2000 个点检查与目标点云的最小距离，
   小于 2 mm 判为碰撞；通过的候选才求预抓取 IK，预抓取通过后再求最终抓取 IK。
   IK 使用多起点阻尼最小二乘（默认 32 个种子），并检查关节限位。只有 `review`
   状态进入人工审核；碰撞和 IK 失败作为弱标签保留。
4. **人工审核**：浏览器/Viser 或 Qt 窗口按帧打乱展示，隐藏模型分数；写入
   `manual.json` 的 yes/no/unsure。只有至少有一个明确人工判断的帧才进入训练。
5. **判别器 LoRA**：导出 HDF5，按采集组划分训练/验证；对 GraspGenX 判别器
   PTv3 最后两级注意力 `qkv/proj` 的低秩分支做 LoRA（rank 8、alpha 16），同时训练
   位姿/夹爪编码器和预测头，冻结 BatchNorm 统计量；用类别平衡 BCE 和早停，合并
   LoRA，重载核验后导出可部署的 `dis/` 权重。**生成器不参与微调，权重不会自动
   替换在线模型。**

**入口**：`ros2 run graspgenx_training workflow auto|review|train ...`；自动浏览
默认 `http://127.0.0.1:8084/`，人工审核默认 `http://127.0.0.1:8083/`。
默认任务目录为 `data/graspgenx_training/<任务名>/`。

**数据要求**：至少两个有标签的独立采集组，训练和验证两侧都要有正负样本；相同
点云重复入库会报错。离线流程的自动拒绝是几何规则的弱标签，不能当成真实抓取失败
数据。

## 3. 模型与算法索引

| 模型/算法 | 所在包 | 用途 | 权重/依赖 |
| --- | --- | --- | --- |
| YOLO26x-seg + LoRAConv | `yolo` | 目标实例分割 | `models/energy_best.pt`、`models/energy_adapter.pt` |
| GraspGenX 生成/判别采样 | `grasp_generation` | 6-DoF 抓取候选与评分 | 外部 v6 权重，`GRASPGENX_CHECKPOINT_DIR` |
| GraspGenX 判别器 LoRA | `graspgenx_training` | 离线抓取质量微调 | 训练后 `runs/<时间戳>/dis/`，需手动部署 |
| cuRoboV2-Fast | `motion_planning` | IK、避自碰撞、两段轨迹优化 | 外部 cuRobo 运行环境 |
| PhysX / Isaac Sim | `isaac_sim_world` | 刚体动力学、接触、RTX 相机 | Isaac 运行时 |
| 阻尼最小二乘 IK、圆弧/端环拟合、侧抓筛选 | `isaac_sim_world`、`graspgenx_training` | 几何校验和离线筛选 | 无学习权重 |
| OpenCV / NumPy / SciPy 点云与矩阵处理 | `yolo`、`grasp_control`、`isaac_sim_world` | 反投影、滤波、刚体变换和可视化 | 系统 Python 环境 |
| RViz2 + Viser | `grasp_control`、`grasp_generation`、`graspgenx_training` | 在线工作台、夹爪标定、离线审核 | RViz2 / Viser |

## 4. 使用 Isaac 与可视化平台总控

这里的“**可视化平台总控**”指 `grasp_control` 提供的 RViz2 `抓取工作台` 面板。
它既是可视化界面，也是在线操作入口；真正的总控逻辑在协调节点里。Isaac 模式下，
`isaac_sim_world` 的 `Workcell` 节点替代实机协调器，负责预热、归零和运动执行。
Viser 只用于夹爪参数向导和离线自动打标/人工审核，不是在线运动总控。

### 4.1 前置条件

- Ubuntu 22.04、ROS 2 Humble，且已安装本工作区的依赖。
- 可用的 Isaac 运行时；默认复用
  `~/.local/share/isaac-bag-demo/6.2/bin/python`。无界面模式仍需要 RTX 渲染。
- 可用的 YOLO 环境 `~/.local/share/energy-lora`（含 Orbbec SDK）。
- 可用的 GraspGenX/cuRobo 环境，默认是 `/home/zrk/work/realman_zx_x86_ws`；
  可用 `REALMAN_WS` 指向其他路径。移动或删除该参考工作区会影响运行。
- 夹爪配置文件已由 Viser 向导生成；两个节点读取同一份
  `src/grasp_generation/assets/x_grippers/engineer_gripper/config.json`。
- 启动前关闭占用实机相机的程序。Isaac 总控使用独立 ROS 域，不要和实机或其他
  仿真共用 `ROS_DOMAIN_ID`。

### 4.2 启动 Isaac + RViz2 总控

```bash
cd /home/zrk/work/Engfineer_robot
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to isaac_sim_world
source install/setup.bash

export ROS_DOMAIN_ID=181
export ROS_LOCALHOST_ONLY=1
ros2 launch isaac_sim_world workcell.launch.py
```

该命令同时启动：

1. Isaac 物理世界（`world.launch.py`，直接控制模式，带腕部相机）；
2. 仿真视觉节点（YOLO 分割和实时点云）；
3. 工作台协调节点（`Workcell`，负责预热、识别、规划和执行）；
4. 显示用 `robot_state_publisher` 和 RViz2 `抓取工作台`。

启动后不要立即点击按钮。面板顶部先显示“正在初始化”，后台依次预热 YOLO、
GraspGenX 和 cuRobo；三者完成且相机、关节反馈上线后，显示绿色的“系统就绪”。
首次 cuRobo 预热可能需要约一分钟。若显示“预热失败”，先查看终端中的错误，
处理资源、模型或设备问题后重启整个 launch。

可选启动参数：

- `headless:=true`：不显示 Isaac 主窗口，但仍运行 RTX 相机渲染；RViz 默认仍会打开，
  需要纯后台时可同时加 `rviz:=false`；
- `rviz:=false`：不打开 RViz，用服务自动化操作；
- `config:=/绝对路径/world.json`：替换场景配置；
- `save_root:=/绝对路径`：指定本轮数据保存根目录；
- `socket:=/绝对路径/xxx.sock`：指定 Isaac 与 ROS 的控制 socket。

关闭 RViz 窗口会结束本次 launch 启动的进程。不要在同一个 socket 或 ROS 域上
同时启动另一套 `workcell`、`auto_pick` 或独立仿真。

### 4.3 面板操作

面板顶部显示轮次、相机/模型状态、当前任务说明和反馈状态；中间两幅图分别是
实时相机预览和本轮冻结的分割图；下方显示目标点数、候选数、保留数、当前抓取
序号，以及抓取/规划图层开关和“全景 / 目标特写 / 机械臂”三个视角按钮。

| 控件 | Isaac 模式的行为 | 实机模式的行为 |
| --- | --- | --- |
| **回到初始位姿 · 六轴归零** | 张开夹爪并把六轴回到零位；若不在零位，先用 cuRobo 规划回零；确认稳定后解锁识别 | 隐藏 |
| **识别分割 · 新一轮** | 等待下一对同步 RGB-D，执行 YOLO 分割和点云清洗，再生成 GraspGenX 候选；新一轮会清除当前显示 | 相同 |
| **轨迹规划与执行** | 优先尝试当前候选，失败后尝试其他候选；规划成功后自动执行接近、直插、闭爪、夹紧回零和松爪 | 按钮名显示为“轨迹规划”，只发布/显示轨迹，不执行 |
| **轨迹预览** | 隐藏；规划成功后直接使用真实仿真关节反馈 | 按轨迹时间在 RViz 中播放机械臂模型，不执行运动 |
| **保存本轮** | 保存当前快照；即使无候选或规划失败也可保存已采集帧 | 相同 |
| **清空显示** | 只清空 RViz 和冻结数据显示，不删除已保存目录 | 相同 |
| 候选滑块 | 在当前轮的保留候选中切换；切换后旧轨迹失效，需重新规划 | 相同 |
| 图层开关 | 机械臂、目标点云、抓取位姿、夹爪模型、规划轨迹、参考网格；Isaac 还提供实时相机点云 | 无实时相机点云 |

**视觉约定**：金色是当前抓取，青框是全开夹持区域，蓝色箭头是其他高分候选的
接近方向；规划图中蓝色为接近段，薄荷绿为直插段。可以关闭夹爪模型查看内部点云。

**操作顺序（手动）**：

1. 等待“系统就绪”和相机/关节在线。
2. 点击 **回到初始位姿**，等待面板显示“六轴已归零 · 夹爪张开”，且识别按钮解锁。
3. 点击 **识别分割**。等待本轮冻结；若没有目标，检查相机画面、光照和目标位置。
4. 查看分割、点云和候选；必要时用滑块选择抓取。点击 **轨迹规划与执行**。
   规划会依次尝试当前候选和其他候选；成功后仿真自动执行，期间不要再次点击。
5. 执行完成后，先点击 **保存本轮** 保存图像、点云、抓取、轨迹和状态。
6. 要抓取下一件目标，重新点击 **识别分割** 开启新一轮。**回到初始位姿** 和开启
   新一轮都会清除当前轮的显示/候选，因此需要保留的数据应先保存。

仿真执行成功后，机械臂会回到六轴零位并松爪；零位下方没有接收工位，能量单元会
在重力作用下掉落，需要重启仿真才能恢复桌上的初始摆放。每轮只允许执行一次；
要再次执行必须先开始新的识别轮次。

### 4.4 服务总控（无界面或程序化操作）

面板上的每个按钮对应一个服务：

| 服务 | 成功含义 |
| --- | --- |
| `/grasp_control/home` | 仅 Isaac 模式提供；接受归零请求并开始张爪/回零 |
| `/grasp_control/recognize` | 接受新一轮识别；需要相机在线，Isaac 下还需要已确认零位和夹爪张开 |
| `/grasp_control/plan` | 接受规划；Isaac 下规划成功后自动接续执行 |
| `/grasp_control/preview` | 实机模式播放轨迹；Isaac 模式会拒绝，实际反馈已显示 |
| `/grasp_control/save` | 接受当前轮快照保存 |
| `/grasp_control/clear` | 只清空显示 |

服务返回 `success` 只表示请求已接受，**不等于任务完成**。所有任务都要看
`/grasp_control/status` 的 `busy`、`stage` 和 `status` 字段；`status` 是 JSON 字符串，
关键字段包括：

- `system_ready`、`warmup_failed`：模型预热是否完成或失败；
- `camera`、`camera_status`、`feedback`、`simulation`：相机、关节和仿真状态；
- `at_zero`、`can_home`、`can_execute`：面板按钮的使能条件；
- `has_frame`、`planned`、`points`、`raw`、`kept`、`rank`、`score`；
- `busy`、`stage`、`status`、`path`、`id`。

在终端中可这样查询（该状态话题是 transient-local）：

```bash
ros2 topic echo --qos-durability transient_local /grasp_control/status --once
```

Isaac 模式的顺序调用示例：

```bash
# 1. 等待 system_ready=true、warmup_failed=false、camera=true、busy=false

# 2. 张爪并回零；等待 busy=false 且 at_zero=true
ros2 service call /grasp_control/home std_srvs/srv/Trigger '{}'

# 3. 新识别；等待 busy=false、has_frame=true 且 kept>0
ros2 service call /grasp_control/recognize std_srvs/srv/Trigger '{}'

# 4. 规划并自动执行；等待 busy=false，规划成功且执行完成
ros2 service call /grasp_control/plan std_srvs/srv/Trigger '{}'

# 5. 保存；等待 busy=false 且 path 非空
ros2 service call /grasp_control/save std_srvs/srv/Trigger '{}'
```

每一步都应等前一个请求结束再发下一个；`busy=true` 时服务会拒绝新任务。
在 Isaac 模式中，`/grasp_control/plan` 会一直占用 `stage`，直到自动执行完成，
因此要等 `busy=false`、`planned=true` 且 `status` 显示执行完成，不能把服务的
`success` 当作抓取完成。面板没有独立急停按钮。需要停止时，直接控制模式下可调用
`/isaac_sim/stop` 取消虚拟控制器当前轨迹；要结束整个仿真流程，请关闭本次 launch。

### 4.5 其他 Isaac 用法

**一次自动视觉抓取**（只针对直立能量单元，适合回归检查和输出数据）：

```bash
source install/setup.bash
export ROS_DOMAIN_ID=178 ROS_LOCALHOST_ONLY=1
ros2 launch isaac_sim_world auto_pick.launch.py
```

终端出现 `VISION_PICK_RESULT` 表示流程已结束；成功条件为双指接触、抬高至少
10 cm 并保持 1.5 s。无窗口运行：

```bash
ros2 launch isaac_sim_world auto_pick.launch.py headless:=true exit_on_done:=true \
  output_dir:="$PWD/.runtime/vision_pick"
```

输出目录包含 `rgbd.npz`、`segmentation.png`、`target_cloud.ply` 和 `result.json`。

**已知位置演示**（不经过视觉管线）：

```bash
ros2 launch isaac_sim_world world.launch.py demo:=true
```

**把独立规划器的轨迹直接送入仿真**（只输出预抓取和直插，不含闭爪/抬升编排）：

```bash
ros2 launch isaac_sim_world world.launch.py trajectory_topic:=/planning/trajectory
```

**复用 EnginerrUp 原 ros2_control/MCU 控制链**：先编译 `rmctrl_msgs`、`rm_hardware`
和 `isaac_sim_world`，启动 `ros2 launch isaac_sim_world ros2_control.launch.py`，再在
另一终端运行 `ros2 run isaac_sim_world pick`。MCU 模式由原控制器独占运动权，
不要同时启动直接控制演示或另一套 controller_manager；完整命令和接口见
[isaac_sim_world 说明](src/isaac_sim_world/README.md)。

### 4.6 常见问题

- **一直停在“正在初始化”**：检查 YOLO、GraspGenX、cuRobo 的运行环境、显存和 GPU；
  查看终端中的 `warmup_*` 日志。预热失败时按钮保持锁定，需修复后重启。
- **“识别分割”或“轨迹规划与执行”按钮灰掉**：确认 `system_ready`、相机在线、
  没有 `busy`；仿真中还必须已确认六轴归零且夹爪张开，规划还要求有候选、当前轮
  未被执行过。
- **没有候选或没有点云**：检查目标是否在相机视野内、分割是否选中目标、深度是否
  有效；再检查夹爪配置是否仍是向导保存的有效版本。
- **实机不能规划**：多为缺少拍摄时刻的相机 TF 或关节反馈；补齐标定后重新识别。
  没有 TF 的点云只能显示，不能用于实机规划。
- **Isaac 相机启动失败**：`headless:=true` 仍需要 RTX 渲染能力；确认使用的是带
  RTX 的 Isaac 运行时，且 `world`/相机进程没有提前退出。
- **误连到实机或其他仿真**：检查 `ROS_DOMAIN_ID` 和 `ROS_LOCALHOST_ONLY`，并确认
  socket 路径没有和另一套 Isaac 共用。

## 5. 数据目录与离线迭代

| 目录 | 内容 |
| --- | --- |
| `data/rosbags/frame_####/` | `data_recorder` 保存的单帧 SQLite3 Bag，含彩色、深度、相机内参 |
| `data/grasp_records/时间戳_round_###/` | 工作台保存的一轮：图像、深度、点云、候选、TF、关节、轨迹和元数据 |
| `data/graspgenx_training/<任务名>/` | 离线任务：`task.json`、清洗点云、自动筛选结果、人工标签、训练运行 |
| `data/graspgenx_training/zero_pose_bags/` | 供离线流程的零位补帧副本；不要在有真实关节的 ROS 域中回放 |
| `.runtime/`、`log/` | 本地运行日志和调试产物；不属于版本管理 |

一轮工作台数据以原子方式落盘，重复目录自动追加 `_v02` 等后缀，不覆盖旧数据。
`data_recorder` 只采数据、不推理。离线训练流程的输入和输出都不会自动触发
在线模型替换：YOLO 合并权重需要手动放入 `src/yolo/models/`，GraspGenX 判别器
需要手动部署到 `GRASPGENX_CHECKPOINT_DIR` 指向的目录。

## 6. 构建、测试与文档

工作区根目录编译：

```bash
cd /home/zrk/work/Engfineer_robot
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

只编译总控仿真所需部分可用
`colcon build --symlink-install --packages-up-to isaac_sim_world`。
各包 README 提供更精确的单独编译、测试和运行命令：

- `rm_description`（目录 `src/description`）：URDF、碰撞球、手眼初值和 RViz 配置，无独立 README
- [yolo 分割、点云与训练](src/yolo/README.md)
- [data_recorder 单帧录制](src/data_recorder/README.md)
- [grasp_generation 夹爪向导与 GraspGenX](src/grasp_generation/README.md)
- [motion_planning cuRobo 规划](src/motion_planning/README.md)
- [grasp_control RViz 工作台](src/grasp_control/README.md)
- [isaac_sim_world 仿真与接口](src/isaac_sim_world/README.md)
- [graspgenx_training 离线训练](src/graspgenx_training/README.md)

常用测试命令：

```bash
source install/setup.bash
colcon test --packages-select grasp_generation motion_planning grasp_control \
  isaac_sim_world graspgenx_training
colcon test-result --verbose

# YOLO 测试需要其独立运行环境
~/.local/share/energy-lora/bin/python -m unittest discover -s src/yolo/test -v
```

## 7. 关键边界与注意事项

1. **实机没有执行接口**：`grasp_control bringup.launch.py` 只会预览、分割、规划、
   预览轨迹和保存；不要把 RViz 中显示的路径当作真机已执行。
2. **规划只做自碰撞**：没有桌面、目标物、储物架或人的碰撞模型。仿真中的
   PhysX 碰撞/重力开启，但规划结果本身不代表真实环境安全。
3. **夹爪 TCP 依赖向导**：生成、规划和显示使用向导的 `fingertip`、夹爪框和开合
   关系；修改配置后生成、规划和显示会读取新配置，必要时重启相关节点。
4. **仿真外参是近似**：Isaac 的腕部相机、桌面和能量单元几何用于演示和联调，
   不能替代实机手眼标定；实机所需的 TF 必须来自本设备标定。
5. **仿真释放后没有接收工位**：成功抓取并回零松爪后，零件会掉落；重启仿真可
   恢复初始摆放。
6. **独立运行环境不可随意移除**：YOLO、GraspGenX、cuRobo 和 Isaac 分别使用其
   运行时，工作区通过脚本引用而不是复制它们。
