"""Shared ROS geometry conversions and Viser configuration path."""
from pathlib import Path

from ament_index_python.packages import get_package_prefix
from geometry_msgs.msg import Pose
import numpy as np
from rclpy.time import Time
from scipy.spatial.transform import Rotation


def config_path(node):
    path = node.declare_parameter('gripper_config', '').value
    if path:
        return Path(path).expanduser().resolve()
    # The wizard writes to the source tree after colcon has installed the nodes.
    prefix = Path(get_package_prefix('grasp_generation'))
    root = prefix.parent if prefix.name == 'install' else prefix.parents[1]
    return root/'src/grasp_generation/assets/x_grippers/engineer_gripper/config.json'


def matrix(p, q):
    xyz = [p.x, p.y, p.z]
    xyzw = [q.x, q.y, q.z, q.w]
    if not np.isfinite(xyz + xyzw).all() or abs(np.linalg.norm(xyzw)-1) > 1e-3:
        raise ValueError('位姿包含非有限值或非单位四元数')
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(xyzw).as_matrix()
    t[:3, 3] = xyz
    return t


def pose_msg(t):
    msg = Pose()
    msg.position.x, msg.position.y, msg.position.z = t[:3, 3].tolist()
    q = msg.orientation
    q.x, q.y, q.z, q.w = Rotation.from_matrix(t[:3, :3]).as_quat().tolist()
    return msg


def base_from_cloud(buffer, header):
    if not header.frame_id:
        raise ValueError('缺少点云坐标系')
    if header.frame_id == 'base_link':
        return np.eye(4)
    tf = buffer.lookup_transform('base_link', header.frame_id, Time.from_msg(header.stamp)).transform
    return matrix(tf.translation, tf.rotation)


def wait_for_config(node):
    import json
    import rclpy
    from .generator import validate
    path = config_path(node)
    while rclpy.ok():
        try:
            config = json.loads(path.read_text())
            validate(config)
            node.get_logger().info(f'已读取夹爪参数 {path}')
            return config
        except (OSError, ValueError, TypeError, KeyError) as exc:
            node.get_logger().warning(
                f'等待有效夹爪参数 {path}，请用 Viser 保存。{exc}', throttle_duration_sec=15.)
            rclpy.spin_once(node, timeout_sec=1.)
    raise KeyboardInterrupt
