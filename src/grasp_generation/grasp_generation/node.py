"""Subscribe to the masked object cloud and publish scored TCP poses."""
import numpy as np
import rclpy
from geometry_msgs.msg import PoseArray, PoseStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py.point_cloud2 import read_points_numpy
from std_msgs.msg import Float32MultiArray
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .frames import base_from_cloud, pose_msg, wait_for_config
from .generator import Generator, process


class GraspNode(Node):
    def __init__(self):
        super().__init__('grasp_generation')
        self.samples = self.declare_parameter('samples', 200).value
        self.minimum = self.declare_parameter('min_cloud_points', 64).value
        self.inside = self.declare_parameter('min_inside_points', 5).value
        if not 1 <= self.samples <= 2000 or min(self.minimum, self.inside) <= 0:
            raise ValueError('检查候选数及最少点数设置')
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.raw = self.create_publisher(PoseArray, '/grasp/raw_poses', 1)
        self.filtered = self.create_publisher(PoseArray, '/grasp/filtered_poses', 1)
        self.best = self.create_publisher(PoseStamped, '/grasp/best_pose', 1)
        self.scores = self.create_publisher(Float32MultiArray, '/grasp/scores', 1)
        self.markers = self.create_publisher(MarkerArray, '/grasp/markers', 1)

    def start(self):
        self.config = wait_for_config(self)
        self.generator = Generator(self.config)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(PointCloud2, '/yolo/target_cloud', self.cloud, qos)
        self.get_logger().info('GraspGenX 就绪，等待 /yolo/target_cloud')

    def cloud(self, msg):
        header = msg.header
        try:
            if not header.frame_id or msg.width * msg.height < self.minimum:
                return self.publish(header, [], [], [])
            points = read_points_numpy(msg, field_names=['x', 'y', 'z']).reshape(-1, 3)
            points = points[np.isfinite(points).all(axis=1)]
            if len(points) < self.minimum:
                return self.publish(header, [], [], [])
            try:
                base_r = base_from_cloud(self.tf, header)[:3, :3]
            except TransformException:
                self.get_logger().warning('缺少相机到基座的 TF，保留相机坐标，跳过朝向修正',
                                          throttle_duration_sec=10.)
                base_r = None
            poses, scores = self.generator.infer(points, self.samples)
            raw, kept, confidence = process(points, poses, scores, self.config, base_r, self.inside)
            self.publish(header, raw, kept, confidence)
            self.get_logger().info(f'目标点 {len(points)}，有效候选 {len(raw)}，保留 {len(kept)}',
                                   throttle_duration_sec=3.)
        except Exception as exc:
            self.get_logger().error(f'生成失败 {exc}', throttle_duration_sec=3.)
            self.publish(header, [], [], [])

    def publish(self, header, raw, kept, scores):
        poses = [pose_msg(t) for t in kept]
        self.raw.publish(PoseArray(header=header, poses=[pose_msg(t) for t in raw]))
        self.filtered.publish(PoseArray(header=header, poses=poses))
        self.scores.publish(Float32MultiArray(data=scores))
        if poses:
            self.best.publish(PoseStamped(header=header, pose=poses[0]))
        if self.markers.get_subscription_count():
            markers = [Marker(header=header, action=Marker.DELETEALL)]
            for index, t in enumerate(kept[:10]):
                arrow = t.copy()
                arrow[:3, :3] = t[:3, :3] @ Rotation.from_euler('y', -np.pi/2).as_matrix()
                arrow[:3, 3] -= .06*t[:3, 2]
                m = Marker(header=header, ns='approach', id=index, type=Marker.ARROW,
                           action=Marker.ADD, pose=pose_msg(arrow))
                m.scale.x, m.scale.y, m.scale.z = .06, .005, .008
                m.color.r, m.color.g, m.color.a = (1. if index == 0 else .2), .9, 1.
                markers.append(m)
            self.markers.publish(MarkerArray(markers=markers))


def main():
    rclpy.init()
    node = GraspNode()
    try:
        node.start()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
