"""Isolated end-to-end ROS check with a real RGB sample and synthetic 1.25 m plane."""
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from sensor_msgs.msg import Image, CameraInfo, PointCloud2

ROOT = Path(__file__).resolve().parents[1]


def main():
    rclpy.init()
    node = rclpy.create_node('check_rgbd_launch')
    received = {}
    topics = {'/camera/color/image_raw': Image, '/camera/depth/aligned': Image,
              '/camera/color/camera_info': CameraInfo, '/yolo/mask': Image,
              '/yolo/masked_depth': Image, '/yolo/target_cloud': PointCloud2,
              '/yolo/segmentation': Image}
    for name, kind in topics.items():
        node.create_subscription(kind, name, lambda msg, key=name: received.update({key: msg}), 1)
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / 'test.npz'
        sample = sorted((ROOT / 'datasets/energy_dataset/images/val').glob('*.png'))[0]
        bgr = cv2.imread(str(sample))
        h, w = bgr.shape[:2]
        z = np.full((h, w), 1.25, np.float32)
        z[::4] = 0
        np.savez(source, bgr=bgr, depth_m=z, intrinsics=[1200., 1200., w/2, h/2])
        env = os.environ.copy()
        env.pop('DISPLAY', None)
        env.pop('WAYLAND_DISPLAY', None)
        process = subprocess.Popen(['ros2', 'launch', 'yolo', 'inference.launch.py', f'source:={source}'],
                                   env=env, start_new_session=True)
        try:
            deadline = time.monotonic() + 30
            while len(received) < len(topics) and time.monotonic() < deadline and process.poll() is None:
                rclpy.spin_once(node, timeout_sec=.2)
            assert received.keys() == topics.keys(), topics.keys() - received.keys()
            cloud = received['/yolo/target_cloud']
            assert all(m.header == cloud.header for m in received.values())
            assert cloud.header.frame_id == 'camera_color_optical_frame'
            assert received['/camera/color/camera_info'].k[0] == 1200.
            mask = np.frombuffer(received['/yolo/mask'].data, np.uint8).reshape(h,w)
            masked = np.frombuffer(received['/yolo/masked_depth'].data, '<f4').reshape(h,w)
            expected = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3)))
            from yolo.pointcloud import Calibration, project
            import yaml
            cfg = yaml.safe_load((ROOT/'config/inference.yaml').read_text())['realtime_inference']['ros__parameters']
            rays = Calibration(w, h, 1200., 1200., w/2, h/2).rays()
            reference, _ = project(bgr, mask, z, rays, cfg)
            np.testing.assert_array_equal(masked, reference)
            assert np.all(expected[masked > 0]) and np.all(masked[masked > 0] == 1.25)
            v, u = np.nonzero(masked)
            assert cloud.width == len(u) > 0
            packed = np.frombuffer(cloud.data, '<f4').reshape(-1,4)
            np.testing.assert_allclose(packed[:,0], (u-w/2)*1.25/1200, atol=1e-6)
            np.testing.assert_allclose(packed[:,1], (v-h/2)*1.25/1200, atol=1e-6)
            np.testing.assert_allclose(packed[:,2], 1.25)
            np.testing.assert_array_equal(packed.view('u1')[:,12:15], bgr[v,u])
            print('PASS', len(received), 'topics,', cloud.width, 'XYZRGB points')
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
            assert process.wait(15) == 0
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
