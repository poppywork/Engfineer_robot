"""Plan from named joint feedback. This node has no actuator clients."""
from pathlib import Path
from time import monotonic

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseArray, PoseStamped
import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformException, TransformListener
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from grasp_generation.frames import base_from_cloud, matrix, pose_msg, wait_for_config
from .planner import Planner, Rejected
from .robot import NAMES


def read_joints(msg):
    if len(msg.position) != len(msg.name) or any(msg.name.count(n) != 1 for n in NAMES):
        raise ValueError('需要完整的 joint_1 至 joint_6 关节反馈')
    q = np.array([msg.position[msg.name.index(n)] for n in NAMES])
    if not np.isfinite(q).all():
        raise ValueError('关节反馈包含非有限值')
    return q


def trajectory(q, ns, header):
    result = JointTrajectory(header=header, joint_names=NAMES)
    for index, row in enumerate(q):
        result.points.append(JointTrajectoryPoint(
            positions=row.tolist(), time_from_start=Duration(nanoseconds=index*ns).to_msg()))
    return result


class PlanNode(Node):
    def __init__(self):
        super().__init__('motion_planning')
        self.distance = self.declare_parameter('retreat_m', .08).value
        self.count = self.declare_parameter('max_candidates', 10).value
        self.timeout = self.declare_parameter('joint_timeout_s', 1.).value
        self.graph = self.declare_parameter('cuda_graph', True).value
        if self.count < 1 or not 0 < self.distance or not 0 < self.timeout:
            raise ValueError('需设置正的后退距离、候选数和关节超时')
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.feedback = None
        self.planner = None
        self.joint_group = MutuallyExclusiveCallbackGroup()
        self.pre = self.create_publisher(PoseStamped, '/planning/pregrasp_pose', 1)
        self.final = self.create_publisher(PoseStamped, '/planning/grasp_pose', 1)
        self.approach = self.create_publisher(JointTrajectory, '/planning/approach_trajectory', 1)
        self.insert = self.create_publisher(JointTrajectory, '/planning/insertion_trajectory', 1)
        self.joined = self.create_publisher(JointTrajectory, '/planning/trajectory', 1)

    def start(self):
        config = wait_for_config(self)
        directory = Path(get_package_share_directory('motion_planning'))/'config'
        self.get_logger().info('正在预热 cuRobo，首次运行可能需要数分钟')
        self.planner = Planner(directory, config, self.graph)
        self.planner.p.warmup(enable_graph=False, num_warmup_iterations=1)
        self.create_subscription(JointState, '/joint_states', self.joints,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
                                 callback_group=self.joint_group)
        self.create_subscription(PoseArray, '/grasp/filtered_poses', self.plan, 1)
        self.get_logger().info('cuRobo 就绪，仅自碰撞检测，仅发布轨迹，不控制机械臂')

    def joints(self, msg):
        if not set(msg.name).intersection(NAMES):
            return
        try:
            self.feedback = (read_joints(msg), monotonic(), Time.from_msg(msg.header.stamp))
        except ValueError as exc:
            self.feedback = None
            self.get_logger().warning(str(exc), throttle_duration_sec=5.)

    def current(self):
        data = self.feedback
        if data is None or monotonic() - data[1] > self.timeout:
            raise ValueError('等待新鲜的 /joint_states')
        q, _, stamp = data
        if stamp.nanoseconds and abs((self.get_clock().now()-stamp).nanoseconds) > self.timeout*1e9:
            raise ValueError('关节消息时间戳过期')
        return q

    def plan(self, msg):
        if not msg.poses:
            return
        try:
            start = self.current()
            base = base_from_cloud(self.tf, msg.header)
            reasons = []
            for i, pose in enumerate(msg.poses[:self.count]):
                try:
                    goal = base @ matrix(pose.position, pose.orientation)
                    pre, first, second, joined, ns = self.planner.plan(start, goal, self.distance)
                except (Rejected, ValueError) as exc:
                    reasons.append(str(exc))
                    continue
                if np.max(abs(self.current()-start)) > .01:
                    raise ValueError('关节位置已变化，放弃本次轨迹')
                header = PoseStamped().header
                header.frame_id = 'base_link'
                header.stamp = self.get_clock().now().to_msg()
                paths = [trajectory(q, ns, header) for q in (first, second, joined)]
                self.pre.publish(PoseStamped(header=header, pose=pose_msg(pre)))
                self.final.publish(PoseStamped(header=header, pose=pose_msg(goal)))
                for publisher, path in zip((self.approach, self.insert, self.joined), paths):
                    publisher.publish(path)
                self.get_logger().info(f'采用第 {i+1} 个抓取，接近 {len(first)} 点，直插 {len(second)} 点')
                return
            self.get_logger().warning(f'{len(reasons)} 个候选均未通过，{reasons[-1]}',
                                      throttle_duration_sec=3.)
        except (TransformException, ValueError) as exc:
            self.get_logger().warning(f'暂停规划，{exc}', throttle_duration_sec=3.)
        except Exception as exc:
            self.get_logger().error(f'本次规划失败，{exc}', throttle_duration_sec=3.)


def main():
    rclpy.init()
    node = PlanNode()
    executor = MultiThreadedExecutor(num_threads=3)
    try:
        node.start()
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        if node.planner is not None:
            node.planner.p.destroy()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
