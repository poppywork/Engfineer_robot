"""Live simulated RGB-D stream with an independent, on-demand YOLO service."""
import io
from pathlib import Path
from threading import Event, Lock, Thread

from grasp_workcell.camera import Segmenter
from ament_index_python.packages import get_package_share_directory
import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import Header, String
from yolo.orbbec_camera import Frame
from yolo.pointcloud import Calibration, Cloud
from yolo.rgbd_topics import image, info, cloud_message

from .self_filter import SelfFilter, remove_robot
from .transport import request, socket_path


class SimCamera(Segmenter):
    def __init__(self):
        super().__init__('isaac_rgbd')
        self.socket = self.declare_parameter('socket', socket_path()).value
        self.robot = SelfFilter(Path(get_package_share_directory('rm_description')))
        self.color = self.create_publisher(Image, '/camera/color/image_raw', 1)
        self.depth = self.create_publisher(Image, '/camera/depth/aligned', 1)
        self.intrinsics = self.create_publisher(CameraInfo, '/camera/color/camera_info', 1)
        self.mask = self.create_publisher(Image, '/yolo/mask', 1)
        self.preview = self.create_publisher(Image, '/grasp_control/live', qos_profile_sensor_data)
        self.points = self.create_publisher(PointCloud2, '/grasp_control/live_cloud', 1)
        self.stop = Event()
        self.capture_lock = Lock()
        self.worker = Thread(target=self.stream, daemon=True)
        self.live = self.declare_parameter('live', False).value
        if self.live:
            self.warmup_error = self.create_publisher(String, '/isaac_sim/yolo_error',
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
            self.worker.start()

    def initialize(self):
        if not self.live:
            self.load()
            return
        try:
            self.load(warmup_frame=np.zeros((self.cfg['height'], self.cfg['width'], 3), np.uint8))
        except Exception as exc:
            # Keep preview and the latched diagnostic alive even if YOLO failed.
            message = str(exc) or type(exc).__name__
            self.get_logger().error(f'YOLO 预热失败：{message}')
            self.warmup_error.publish(String(data=message))

    def infer_mask(self, bgr):
        mask, confidence = super().infer_mask(bgr)
        if not self.live or mask.any():
            return mask, confidence
        # The side-lying cap faces camera-left. Keep the depth and intrinsics unrotated.
        mask, confidence = super().infer_mask(cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE))
        return cv2.rotate(mask, cv2.ROTATE_90_COUNTERCLOCKWISE), confidence

    def next_frame(self):
        # Preview and segmentation share the simulator's single-slot capture queue.
        with self.capture_lock:
            data = request(self.socket, {'op': 'rgbd'}, timeout=18.)
        with np.load(io.BytesIO(data), allow_pickle=False) as pair:
            stamp = Time(nanoseconds=int(pair['stamp_ns'])).to_msg()
            header = Header(stamp=stamp, frame_id='camera_color_optical_frame')
            bgr, raw = pair['bgr'], pair['depth_m']
            h, w = bgr.shape[:2]
            cal = Calibration(w, h, *pair['intrinsics'])
            filtered = remove_robot(raw, cal, self.robot.spheres(pair['joints']))
        self.color.publish(image(header, bgr, 'bgr8'))
        self.depth.publish(image(header, raw, '32FC1'))
        self.intrinsics.publish(info(header, cal))
        return Frame('isaac', header, bgr, filtered, cal)

    def stream(self):
        while rclpy.ok() and not self.stop.is_set():
            try:
                f = self.next_frame()
                small = cv2.resize(f.bgr, (320, 240), interpolation=cv2.INTER_AREA)
                self.preview.publish(image(f.header, small, 'bgr8'))
                # Subsample only for display. Recognition uses the full filtered frame.
                z = f.depth[::3, ::3]
                i, j = np.nonzero(z > 0.)
                d = z[i, j]
                u, v = j*3, i*3
                xyz = np.column_stack(((u-f.cal.cx)*d/f.cal.fx, (v-f.cal.cy)*d/f.cal.fy, d))
                cloud = Cloud(xyz.astype(np.float32), f.bgr[v, u, ::-1])
                self.points.publish(cloud_message(f.header, cloud))
            except Exception as exc:
                if rclpy.ok() and not self.stop.is_set():
                    self.get_logger().warning(f'等待仿真相机，{exc}', throttle_duration_sec=5.)
            self.stop.wait(.12)

    def segment(self, req, result):
        result = super().segment(req, result)
        if not result.error:
            self.mask.publish(result.mask)
        return result


def main():
    rclpy.init()
    node = SimCamera()
    try:
        node.initialize()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.stop.set()
        if node.worker.is_alive():
            node.worker.join(2.)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
