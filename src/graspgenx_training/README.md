# GraspGenX 判别器离线训练

整个流程只读单帧 Bag、模型和标定，不连接相机，不发布运动指令。工作目录默认在 `data/graspgenx_training/<任务名>/`。启动前在每个新终端执行

```bash
cd ~/work/Engfineer_robot
source install/setup.bash
```

使用已有的 `~/.local/share/energy-lora` 进行 YOLO 分割，使用 `grasp_generation/scripts/runtime.sh` 中的 GraspGenX 环境和权重生成候选并训练。可选桌面窗口使用现有的 `~/.local/share/xanylabeling-env`。训练和生成使用 CUDA，建议先关闭占用显存的推理进程。无需升级 Python、Torch、CUDA。

## 自动打标界面

在已加载工作空间的终端运行

```bash
ros2 run graspgenx_training workflow auto two_point_zero --window
```

仅用浏览器时去掉 `--window`，在本机打开 http://127.0.0.1:8084/ 。若端口已占用请使用终端给出的地址。可省略任务名打开最近的两点筛选任务。没有结果时直接进入「新建任务」页操作。自动打标与默认 8083 端口上的人工审核独立运行。桌面模式关闭窗口会停止该窗口启动的批次。

- **筛选回看**　默认读取已保存的结果，不运行模型。可切换帧、查看分割叠加图、原图、掩码和清洗后的点云。绿色表示通过，红色表示碰撞，橙色表示预抓取 IK 失败，紫色表示最终抓取 IK 失败。通过表示两点可达，未检查路径。通过「显示范围」过滤分组，拖动组内序号选择候选，查看分数、最近距离和两次 IK 状态。小夹爪为缩放图标，白箭头从后退 8 cm 的预抓取点指向 TCP。勾选「显示所选夹爪实体」可查看原尺寸夹爪。
- **批次统计**　查看各阶段数量、通过率、当前参数、失败帧和人工审核进度。「刷新任务」重新读取磁盘记录。页面只读人工标签。已完成且有通过候选的任务会给出独立的人工审核命令。
- **新建任务**　默认选择补齐零位的 Bag。更换路径后点击「扫描目录」，用首尾帧选取连续范围，或在「指定帧」填 `frame_0015,frame_0058` 覆盖范围。可设置信度、每帧候选数、碰撞距离、表面采样、IK 参数及外参、分组文件。阈值只影响新任务，预抓取距离固定为 8 cm。点击开始后先分割整批图像，再生成并筛选抓取候选，两个阶段各占进度的一半。切换至回看页可跟随最新完成帧，取消跟随后可浏览其他帧。停止会终止本界面启动的计算，已完成的筛选记录可以回看，未完成的批次不能进入审核和训练。重新运行须使用新任务名。
- 在 Wayland 与 NVIDIA 混合显卡环境中，桌面查看器使用 XWayland 和 NVIDIA 渲染 WebGL，只影响当前查看器进程。

## 1. 补齐零位采集信息与自动筛选

当前这一批 58 个 Bag 的六个关节均由操作者确认在 0°。原始数据保留在 `data/rosbags`。补全副本位于 `data/graspgenx_training/zero_pose_bags`，原有图像和内参消息按原始字节保留。每帧增加同一时刻的 `/joint_states`、`/tf` 和 `/tf_static`。关节值来自采集说明，没有编码器实测反馈。夹爪开度没有记录，未添加虚构的夹指关节角。

`capture.json` 记录来源、每帧时间戳、六轴零位、URDF 校验值和外参来源。`transforms.yaml` 给出各帧的 `T_base_camera`。由 `engineer_camera.urdf` 的零位正解得到 `T_base_link4`，再乘以 `handeye_urdf.yaml` 中的 `T_link4_camera`。相机安装位置属于估算值，仅供离线模拟。避免在真实机器人 ROS 域中回放带有关节及 TF 的副本。

现有两点筛选任务名为 `two_point_zero`，可直接进入第 2 步。其他已确认零位的数据可用以下命令创建独立副本。务必换用新的输出目录。

```bash
ros2 run graspgenx_training workflow backfill-zero --bags /原始单帧目录 --output /新副本目录
```

新任务默认读取 `data/rosbags/frame_*`。会匹配本批次记录中的目录、帧名、时间戳和光学坐标系，也可用 `--bags` 指定补全副本目录。没有匹配记录的帧需要提供 `--transforms 文件.yaml`，每个选中的帧名对应一个从相机光学系到基座系的 4×4 齐次矩阵，平移单位米。不会把之后拍摄的新帧自动当成零位。

```bash
ros2 run graspgenx_training workflow prepare batch_01
ros2 run graspgenx_training workflow prepare small_01 --frames frame_0015 frame_0058 --samples 32
```

第一条运行整批，第二条仅处理选定帧。可加 `--confidence 0.45` 单独调整本批 YOLO 置信度。使用不同的任务名防止覆盖。旧版任务 `pilot` 仍按原记录复核，不会被重新标记为两点 IK。

1. 批量读取 ROS 2 Bag，使用 `yolo/config/inference.yaml` 配置及同一个 `project()` 函数进行实例分割和目标点云清洗。
2. GraspGenX 根据当前 Engineer 夹爪参数生成候选。检查刚体矩阵、按评分排序、翻正对称夹爪，分别保存相机系下的夹爪原点和 TCP。训练流程不按夹指之间的点数淘汰候选。
3. 夹爪碰撞检查使用全开 URDF 网格表面采样 2000 点，距目标云小于 2 mm 判为碰撞。此近似可能漏掉穿透，也可能把期望接触判成碰撞。
4. 只有通过碰撞检查的候选才求解预抓取 IK。预抓取保持抓取姿态，沿 TCP 局部 Z 轴负方向后退 0.08 m。只有预抓取通过才求最终抓取 IK。两点都在关节限位内求解成功才进入 Viser。未检查上抬、轨迹、环境碰撞或实际夹持稳定性。数值求解失败可能受初值影响。

可选 `--groups 文件.yaml`，以帧名为键、采集组名字符串为值。默认每个独立 Bag 为一组。同一摆放位置或连续近似帧建议分到同组，避免相似场景同时出现在训练集和验证集。例如以下文件将三帧分到两组

```yaml
frame_0001: scene_a
frame_0002: scene_a
frame_0003: scene_b
```

任务保留 `task.json` 参数快照和跳过原因、`clouds/` 原图及清洗点云、`mesh.npz` 夹爪和采样点、`auto/` 逐候选结果。每帧独立记录。新任务中 `pre_base` 和 `grasp_base` 是基座系下的两个 TCP 目标，`ik` 两列依次对应预抓取、最终抓取。-1 表示未检查，0 表示未通过，1 表示通过。参数见 `config/workflow.yaml`，也可传 `--config 文件.yaml`，新设置对新任务生效。

## 2. 人工复核

```bash
ros2 run graspgenx_training workflow review two_point_zero --window
```

只用浏览器时去掉 `--window`，打开终端给出的本机地址，默认 http://127.0.0.1:8083/ 。单人操作，同一任务一次只开一个服务。

鼠标旋转点云，滚轮缩放。检查夹持位置、接近方向和两指是否包住物体。深度着色便于观察暗色物体，取消勾选可看真实颜色。候选按帧打乱，隐藏模型分数。点击接受、不合理或不确定后自动写入 `manual.json` 并进入下一项。支持撤销本次运行的操作，切换帧或拖动序号可复查并改判，退出重开后从未审核项继续。

## 3. 导出与微调

```bash
ros2 run graspgenx_training workflow train two_point_zero --check-only
ros2 run graspgenx_training workflow train two_point_zero
```

`--check-only` 仅检查标签及分组并导出本包使用的 HDF5。实际训练另建独立时间戳目录，按启动时已保存的人工判断重新导出。建议完成整轮审核再训练。先将有效场景写入 HDF5 的 `scenes` 组，再按采集组划分，使用 HDF5 硬链接将各场景分配给 `train` 或 `val`。保存各帧时间戳、变换、两点 IK 及模拟来源，权重摘要中同步记录外参来源。

- 人工接受为正样本，人工不合理及自动筛掉的候选（collision、ik_pre、ik_grasp）为负样本，记录每项来源。未审和不确定不参与。只有至少一项人工接受或不合理的帧才纳入。自动拒绝是几何规则给出的弱标签，不能当作真实抓取失败记录。
- 至少需要两个有标签的独立组，训练和验证两侧都需要正负样本。按组固定种子划分，约 20% 留作验证。相同点云重复入库会报错。两帧试验只能验证流程。
- 训练输入为一同去中心化的点云和夹爪原点位姿，条件使用任务保存的全开和半开框。训练前建议复核当前 Viser 半开框 21 mm 是否符合实际。改动夹爪配置后请重新生成任务。
- 仅微调判别器。复用 gripper_label_ws 的 LoRA 实现，PTv3 最后两级注意力投影使用 rank 8、alpha 16，同时训练位姿、夹爪编码器及预测头，冻结 BatchNorm 统计量。使用类别平衡 BCE，默认最多 30 轮，连续 3 轮验证损失未改善则停止，可用 `--epochs 10` 调整上限。
- 每次输出在任务下 `runs/<时间戳>/`。包含 `dataset.h5`、`split.json`、`task.json`、`metrics.json`、`summary.json` 和 LoRA 适配器。Top1 是有正样本的验证帧中，最高分候选被标为正样本的比例。恢复验证损失最低的权重，合并 LoRA 后重载并核对推理结果。通过后生成 `dis/config.yaml`、`dis/epoch_*.pth` 和指向原生成器的 `gen` 链接。部署使用合并权重，单独的适配器不含任务头。不会自动替换在线模型。

## 编译及测试

```bash
cd ~/work/Engfineer_robot
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to graspgenx_training
source install/setup.bash
colcon test --packages-select graspgenx_training --return-code-on-test-failure
ros2 run graspgenx_training workflow --help
```
