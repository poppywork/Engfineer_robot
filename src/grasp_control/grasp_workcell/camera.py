"""Keep preview live. One service call processes one newly acquired RGB-D pair."""
import sys
sys.path.append('/usr/lib/python3/dist-packages')
from contextlib import closing
from pathlib import Path
from threading import Condition, Event, Thread
from time import monotonic

import cv2
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Header
from ament_index_python.packages import get_package_share_directory
import yaml

from grasp_control.srv import Segment
from yolo.camera_capture import default_directory
from yolo.orbbec_camera import aligned_frames, load_frame
from yolo.realtime_inference import extract
from yolo.rgbd_topics import image, info


class Segmenter(Node):
    """Shared YOLO service for live, replay and simulated RGB-D sources."""
    def __init__(self, name):
        super().__init__(name)
        path = Path(get_package_share_directory('yolo'))/'config/inference.yaml'
        self.cfg = yaml.safe_load(path.read_text())['realtime_inference']['ros__parameters']

    def load(self, warmup_frame=None):
        import torch
        from ultralytics import YOLO
        self.path = Path(self.cfg['model'] or default_directory().parents[1]/'models/energy_best.pt')
        self.device_id = 0 if torch.cuda.is_available() else 'cpu'
        self.model = YOLO(self.path, task='segment')
        self.model.to('cuda:0' if self.device_id == 0 else 'cpu')
        # Do not advertise segmentation until its first inference has completed.
        if warmup_frame is not None:
            self.infer_mask(warmup_frame)
            if self.device_id == 0:
                torch.cuda.synchronize()
        self.create_service(Segment, '/grasp_control/segment', self.segment)
        self.get_logger().info(f'YOLO 就绪，{self.path}')

    def infer_mask(self, bgr):
        prediction = self.model.predict(bgr, conf=self.cfg['confidence'],
            device=self.device_id, quantize=16 if self.device_id == 0 else None,
            verbose=False, imgsz=self.cfg['imgsz'], retina_masks=True)[0]
        mask, _ = extract(prediction, bgr.shape[:2], False)
        return mask, float(prediction.boxes.conf.max()) if mask.any() else 0.

    def segment(self, request, result):
        result.round_id = request.round_id
        try:
            frame = self.next_frame()
            mask, confidence = self.infer_mask(frame.bgr)
            result.color = image(frame.header, frame.bgr, 'bgr8')
            result.depth = image(frame.header, frame.depth, '32FC1')
            result.mask = image(frame.header, mask, 'mono8')
            result.intrinsics = info(frame.header, frame.cal)
            result.model = str(self.path)
            result.confidence = confidence
        except Exception as exc:
            result.error = str(exc) or type(exc).__name__
        return result


class Camera(Segmenter):
    def __init__(self):
        super().__init__('workcell_camera')
        self.source = self.declare_parameter('source', 'auto').value
        self.preview = self.create_publisher(Image, '/grasp_control/live', qos_profile_sensor_data)
        self.frame = None
        self.stop = Event()
        self.cv = Condition()
        self.device = Thread(target=self.capture, daemon=True)
        self.device.start()

    def header(self):
        return Header(stamp=self.get_clock().now().to_msg(), frame_id=self.cfg['frame_id'])

    def capture(self):
        def running():
            return not self.stop.is_set() and rclpy.ok()

        def replay():
            while running():
                yield load_frame(self.source, self.header())
                self.stop.wait(.15)

        last = 0.
        while running():
            try:
                frames = (aligned_frames(self.cfg, self.header, running, self.get_logger())
                          if self.source == 'auto' else replay())
                with closing(frames):
                    for frame in frames:
                        if frame.depth is None:
                            raise ValueError('需要包含对齐深度的 RGB-D npz 文件')
                        with self.cv:
                            self.frame = frame
                            self.cv.notify_all()
                        if monotonic() - last >= .12 and self.preview.get_subscription_count():
                            small = cv2.resize(frame.bgr, (320, round(320*frame.bgr.shape[0]/frame.bgr.shape[1])), interpolation=cv2.INTER_AREA)
                            self.preview.publish(image(frame.header, small, 'bgr8'))
                            last = monotonic()
            except Exception as exc:
                if running():
                    self.get_logger().warning(f'相机等待重试，{exc}', throttle_duration_sec=10.)
                    self.stop.wait(1.)

    def next_frame(self):
        with self.cv:
            old = self.frame
            if not self.cv.wait_for(lambda: self.frame is not None and self.frame is not old, timeout=3.):
                raise RuntimeError('3 秒内未收到新的 RGB-D 帧')
            return self.frame


def main():
    rclpy.init()
    node = Camera()
    try:
        node.load()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.stop.set()
        node.device.join(3.)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
