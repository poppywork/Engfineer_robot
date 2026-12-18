# YOLO 实例分割与目标点云

默认启动方式和点云话题见下方「RGB-D 实时分割」章节。

## 彩色数据采集

适用于 Ubuntu 22.04、ROS 2 Humble 和带图形界面的 OpenCV。使用 Linux UVC 驱动采集奥比中光彩色画面，不读取深度流。

## 构建与运行

在工作区根目录执行

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select yolo
source install/setup.bash
ros2 launch yolo capture.launch.py
```

点击预览窗口使其获得焦点，切换到英文输入法。按 S 将当前原始彩色帧保存为 PNG，按 Q 或关闭窗口退出。底栏显示实际采集尺寸、预览帧率和本次保存数量。预览宽度为 960 像素，保存时保留相机输出尺寸且不包含底栏。

默认照片保存在本包的 `datasets/raw/`，文件名包含日期、时间和微秒。图片和模型默认不进入 Git，请自行备份。

## 参数

launch 启动时读取 `config/capture.yaml`。直接运行节点使用代码默认值，可在命令行覆盖参数，例如

```bash
ros2 run yolo camera_capture --ros-args -p width:=1280 -p height:=720 -p fps:=30 -p save_dir:=$HOME/photos
```

默认 device 为 auto，按照 USB 标识 2bc5:0511 选择彩色设备。多台相机同时连接时可指定 `-p device:=/dev/video2`。采集使用 MJPG，默认请求 1920×1080、30 帧每秒。实际帧率取决于 USB 带宽和电脑负载。

## energy 实例分割数据集

使用 `datasets/energy_dataset/data.yaml`。train 是 36 张原图及其衍生图，共 720 张。val 是 12 张未增强的原图。test 指向 robustness，来自这 12 张原图的 120 张增强图，仅供抗干扰评估。它与验证集同源，无法估计独立新场景的泛化效果。

原图按文件名排序从 1 编号。第 9、35 张无多边形，跳过。第 49 张在导出时修复自交，只取主体。只转换 energy 多边形。建议查看 `datasets/preview/originals.jpg`，确认物体内部空隙是否按同一标准标注。图片来源和操作可在 manifest.csv 中查找。

## 重新生成

在 src/yolo 目录运行。需安装 NumPy、OpenCV、PyYAML、Shapely 2 和 Ultralytics。此脚本针对本批次单实例照片，修改原图后请先更新 config/augmentation.yaml 中的验证编号和检查脚本中的预期数量。先另存已有输出目录、预览目录和 ZIP。

```bash
python3 -m yolo.export_dataset
python3 -m yolo.check_dataset
```

原始 PNG 原样复制。增强图片使用 JPEG 质量 96，固定随机种子。ZIP 包含图片、标签、类别、数据集配置和来源清单，预览单独保存。训练前请确认本机 Ultralytics 版本支持目标模型。

## YOLO26x-seg LoRA 训练

在 src/yolo 目录执行 `bash run_lora.sh --smoke` 做 48 张图的一轮试跑，`bash run_lora.sh` 运行正式训练。输出目录分别为 runs/energy_smoke 和 runs/energy_lora，重复运行前先归档相应目录。进度见 runs/smoke.log 和 runs/train.log。使用本机 ~/.local/share/energy-lora 环境（Ultralytics 8.4.239，共用本机 PyTorch 2.5.1+cu121 和 torchvision 0.20.1），无需修改 ROS 环境。

config/train_lora.yaml 指定第 8、10、13、16、19、22 层的 1×1 卷积适配器。固定其他骨干及特征融合层权重和 BatchNorm 统计量，更新低秩分支及分割头。预热期间梯度累积逐步增加，之后目标有效批量 16。按真实验证集的 Mask mAP50-95 选择最佳 EMA 权重。

训练结束后自动合并权重，在一张真实图片上比较合并前后的原始预测张量。models/energy_adapter.pt 保存低秩分支、输出头和配置，models/energy_best.pt 可直接由支持 YOLO26 的 Ultralytics 加载。原始训练检查点含自定义层，需在本项目环境加载。合并或评估中断时可单独执行以下命令：

```bash
export PATH="$HOME/.local/share/energy-lora/bin:$PATH"
export YOLO_CONFIG_DIR="$HOME/.local/share/energy-lora/ultralytics-config"
unset PYTHONPATH
python -m yolo.merge_lora
python -m yolo.evaluate
```

真实验证与同源增强测试指标分别写入 runs/energy_lora/val.json 和 test.json。两组指标请分开解读。

## RGB-D 实时分割

从工作区根目录编译。日常使用只需加载工作区并启动。默认不导入 PyQt5、不打开窗口。使用 Ctrl+C 退出。

```bash
cd ~/work/Engfineer_robot
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select yolo
source install/setup.bash
ros2 launch yolo inference.launch.py
```

自动模式等待 USB 厂商 ID 2bc5，通过 Orbbec SDK 打开第一台设备的彩色流和深度流。请关闭占用相机的采集窗口。默认请求 640×480 MJPEG、30 FPS，无法匹配时使用 SDK 默认彩色配置。深度使用 SDK 默认配置。启用 SDK 软件 D2C 对齐及帧同步，按系统时间戳丢弃相差超过 35 ms 的帧。对齐尺寸或内参不匹配时拒绝投影。无相机或断开时自动重试。

使用 models/energy_best.pt 获取原始像素尺寸的实例掩码，选择置信度最高的一个 energy。没有目标时输出空掩码、全零目标深度和宽度为零的点云。相机掉线时停止发布，下游应检查时间戳和超时。点云只包含本视角可见且有有效深度的表面。

| ROS 2 话题 | 消息及单位 |
|---|---|
| /camera/color/image_raw | sensor_msgs/Image，bgr8 |
| /camera/depth/aligned | sensor_msgs/Image，32FC1，米 |
| /camera/color/camera_info | sensor_msgs/CameraInfo，彩色内参及畸变 |
| /yolo/mask | sensor_msgs/Image，mono8，0 或 255，腐蚀前 |
| /yolo/masked_depth | sensor_msgs/Image，32FC1，米，目标外及无效值为 0 |
| /yolo/target_cloud | sensor_msgs/PointCloud2，x、y、z、rgb，米，PCL 打包颜色 |
| /yolo/segmentation | sensor_msgs/Image，bgr8，订阅时生成 |

各话题使用同一帧的 ROS 接收时间，按推理速度发布。坐标系 camera_color_optical_frame 的 X 向右、Y 向下、Z 向前。未转换到机械臂基座。使用彩色内参和畸变系数生成射线，按深度反投影。深度图无效值需在使用时过滤。

config/inference.yaml 中 min_depth_m / max_depth_m 默认 0.15 至 6 米，erode_px 默认收缩掩码边缘 1 像素。voxel_m 和 outlier_neighbors 为 0 时关闭点云降采样和统计滤波，可分别试用 0.005 和 12。后两项是默认关闭的附加滤波。默认阈值为 0.5。更改后重启节点。

### 调试显示与保存

```bash
ros2 launch yolo inference.launch.py visualize:=true
```

开启时显示彩色分割、选中目标掩码、目标深度伪彩色及点云斜视投影。Z 是点云深度中位数。S 保存标注图到 results/，有有效点时同时在 results/pointcloud/ 保存彩色 PLY。空格暂停或继续，M 切换分割显示，B 切换检测框，Q 退出。也可以在 RViz2 中将 Fixed Frame 设为 camera_color_optical_frame，添加 PointCloud2，选择 /yolo/target_cloud 和 RGB8。

可追加 `source:=/绝对路径/帧.npz` 回放已对齐的一帧，包含 bgr（H×W×3 uint8）、depth_m（H×W 米）、intrinsics（fx、fy、cx、cy），可选 distortion（OpenCV 顺序 5 或 8 项）。文件输入只发布一次，先启动订阅者。指定普通图片或 /dev/videoN 时只做二维识别。没有深度时不发布三维数据。

### 环境与验证

使用本机 ~/.local/share/energy-lora 的 Python 3.10、ROS 2 Humble 和系统 PyQt5。CUDA 不可用时回退至 CPU。Orbbec 依赖使用 [官方 Python 绑定 main 分支](https://github.com/orbbec/pyorbbecsdk/tree/main) 的 SDK 1.10.16，通过 CMake 编译，源码和安装目录位于 ~/.local/share/energy-lora/orbbec-src/pyorbbecsdk-main，环境内 orbbec-v1.pth 指向该目录的 install/lib。请保留该目录。

工作区根目录运行以下测试。第二项在独立 ROS 域内使用验证图片、模拟内参和带无效行的 1.25 米平面，逐点验证颜色和三维坐标。

```bash
source install/setup.bash
~/.local/share/energy-lora/bin/python -m unittest discover -s src/yolo/test -v
ROS_DOMAIN_ID=73 ~/.local/share/energy-lora/bin/python src/yolo/test/check_rgbd_launch.py
```

实机接入后用 `ros2 topic hz /yolo/target_cloud` 检查发布频率。在调试窗口检查目标轮廓、背景混入和遮挡边缘，并用已知距离核对 Z。离线测试无法验证硬件标定与实际帧率。

## 目标点云清洗

`config/inference.yaml` 默认启用 `clean_target`。沿用 realman_zx_x86_ws 的目标点处理，在奥比中光已对齐深度网格上进行 20 近邻距离与 MAD 检查，结合 8 邻域深度连续性判断孤立点，再剔除小簇和远离主体的簇。清洗后确定性限至 30000 点，少于 50 点时本帧输出空点云。默认不开启旧的体素及统计滤波。

`/yolo/target_cloud` 和 `/yolo/masked_depth` 共用最终保留的像素，原始分割掩码和相机深度不变。输出仍为相机光学系，未引入参考工程的多视角融合和机械臂自身剔除。实时节点、RViz 控制包和离线训练读取同一份参数。
