# RGB-D 单帧录制

使用本机已有的 Orbbec SDK 和 yolo 包中的相机、图像格式转换代码。录制时不运行推理模型。请先关闭其他占用相机的程序。

```bash
cd ~/work/Engfineer_robot
source install/setup.bash
ros2 run data_recorder bag_recorder
```

窗口获得焦点后，按 **S** 保存当前显示的 RGB-D 帧。**Q** 或关闭窗口会等待已提交的写入结束并释放相机。画面过期或相机断开时会暂停保存并自动重试连接。

每次按键创建一个独立的 SQLite3 格式 ROS 2 Bag，默认位置为工作空间的 `data/rosbags/frame_0001/`，重启后继续编号。可在启动命令后增加 `--ros-args -p save_dir:=/绝对路径` 自定义目录。

| 话题 | 每个 Bag 的内容 |
| --- | --- |
| /camera/color/image_raw | 一张 BGR8 彩色图 |
| /camera/depth/aligned | 一张与彩色图对齐的 32FC1 深度图，单位米 |
| /camera/color/camera_info | 一份彩色相机内参和畸变参数 |

三条消息共用同一个 ROS 时间戳。相机不支持硬件同步时，使用系统时间戳配对，允许最大偏差 35 毫秒。右侧深度伪彩色仅用于预览，保存时保留实际深度值。

可用以下命令查看或回放第一帧，回放前先启动订阅端。

```bash
ros2 bag info data/rosbags/frame_0001
ros2 bag play data/rosbags/frame_0001
```
