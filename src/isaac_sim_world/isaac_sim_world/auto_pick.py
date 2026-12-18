"""One RGB-D exposure, a checked plan and physical grasp in the virtual controller."""
import json
from pathlib import Path
from time import monotonic

from ament_index_python.packages import get_package_share_directory
import cv2
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, Image
from std_msgs.msg import Bool, Header, String
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectory
import yaml

from grasp_control.srv import Segment
from grasp_workcell.records import Round
from grasp_generation.frames import base_from_cloud, config_path
from grasp_generation.generator import Generator, process
from motion_planning.node import trajectory
from motion_planning.planner import Planner, Rejected, retime
from yolo.rgbd_topics import cloud_message, image
from .energy import fit_waist, side_goals
from .mount import robot_xml
from .model import Model


def share(package):
    return Path(get_package_share_directory(package))


def settings(package, name, file='node.yaml'):
    return yaml.safe_load((share(package)/'config'/file).read_text())[name]['ros__parameters']


class AutoPick(Node):
    def __init__(self):
        super().__init__('isaac_auto_pick')
        path = self.declare_parameter('config', str(share('isaac_sim_world')/'config/world.json')).value
        self.cfg = json.loads(Path(path).read_text())
        self.dest = self.declare_parameter('output_dir', '').value
        self.model = Model(share('rm_description')/'urdf/engineer_camera.urdf', self.cfg['tcp_offset'])
        self.gripper = json.loads(config_path(self).read_text())
        self.tf = Buffer(cache_time=Duration(seconds=30))
        self.listener = TransformListener(self.tf, self)
        self.segment = self.create_client(Segment, '/isaac_sim/segment')
        self.cloud = self.create_publisher(PointCloud2, '/yolo/target_cloud', 1)
        self.overlay = self.create_publisher(Image, '/yolo/segmentation', 1)
        self.arm = self.create_publisher(JointTrajectory, '/isaac_sim/joint_trajectory', 1)
        self.fingers = self.create_publisher(Bool, '/isaac_sim/close_gripper', 1)
        self.state = None
        self.create_subscription(String, '/isaac_sim/status', self.receive, 1)
        self.report = {'success': False}

    def receive(self, msg):
        self.state = json.loads(msg.data)

    def until(self, predicate, description, timeout=15.):
        deadline = monotonic()+timeout
        while not predicate():
            if monotonic() >= deadline:
                raise TimeoutError(description)
            rclpy.spin_once(self, timeout_sec=.05)
            if self.state and self.state['demo'] != 'idle':
                raise RuntimeError('自动抓取已停止或控制器正在演示')

    def wait(self, seconds):
        end = self.state['time']+seconds
        self.until(lambda: self.state['time'] >= end, '仿真时钟停止')

    def observe(self):
        self.until(lambda: self.state and self.state['time'] > 1. and self.segment.service_is_ready()
                   and self.arm.get_subscription_count() and self.fingers.get_subscription_count(),
                   '等待仿真、虚拟控制器和 YOLO 超时', 90.)
        if self.state['moving'] or abs(self.state['grip']) > .001:
            raise ValueError('请从静止、张爪状态开始')
        initial = np.array(self.state['q'])
        future = self.segment.call_async(Segment.Request(round_id=1))
        self.until(future.done, 'RGB-D 识别超时', 35.)
        r = Round(1, 'isaac', self.gripper)
        r.ingest(future.result(), settings('yolo', 'realtime_inference', 'inference.yaml'))
        self.cloud.publish(cloud_message(r.header, r.cloud))
        self.overlay.publish(image(r.header, r.overlay, 'bgr8'))
        self.report.update(confidence=r.confidence, points=len(r.cloud.xyz))
        if self.dest:
            d = Path(self.dest)
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d/'segmentation.png'), r.overlay)
            np.savez(d/'rgbd.npz', bgr=r.rgb, depth_m=r.depth, mask=r.mask,
                     intrinsics=[r.cal.fx, r.cal.fy, r.cal.cx, r.cal.cy])
            r.cloud.save(d/'target_cloud.ply')
        if not r.mask.any():
            raise ValueError('YOLO 未检出能量单元')
        stamp = Time.from_msg(r.header.stamp)
        self.until(lambda: self.tf.can_transform('base_link', r.header.frame_id, stamp),
                   '缺少拍摄时间的相机 TF', 4.)
        r.base = base_from_cloud(self.tf, r.header)
        xyz = r.cloud.xyz @ r.base[:3, :3].T + r.base[:3, 3]
        center = fit_waist(xyz, self.cfg['table_size'], self.cfg['base_position'])
        self.report['center_base_m'] = center.tolist()
        self.get_logger().info(f'YOLO {r.confidence:.3f}，{len(xyz)} 点，腰部中心 {center.round(4)} m')
        return initial, r, center

    def plan(self, initial, r, center):
        gg = settings('grasp_generation', 'grasp_generation')
        mp = settings('motion_planning', 'motion_planning')
        poses, scores = Generator(self.gripper).infer(r.cloud.xyz, gg['samples'])
        _, kept, _ = process(r.cloud.xyz, poses, scores, self.gripper, r.base[:3, :3], gg['min_inside_points'])
        self.report['candidates'] = len(kept)
        goals = list(side_goals([r.base @ p for p in kept], center,
                                self.gripper['fingertip'][2], self.model.tcp[2, 3]))
        if not goals:
            raise ValueError('GraspGenX 无可用侧向抓取')
        self.get_logger().info(f'GraspGenX 保留 {len(kept)} 个候选，正在用 cuRobo 检查侧抓轨迹')
        planner = Planner(share('motion_planning')/'config', self.gripper, mp['cuda_graph'],
                          urdf_xml=robot_xml(self.model.path))
        try:
            planner.p.warmup(enable_graph=False, num_warmup_iterations=1)
            for rank, goal in goals[:mp['max_candidates']]:
                try:
                    _, _, _, path, ns = planner.plan(initial, goal, mp['retreat_m'])
                    q = path[-1].astype(float)
                    # Continue vertically using local IK and certify the whole lift before moving.
                    lift = [q]
                    for u in np.linspace(0., 1., 31)[1:]:
                        p = center + [0, 0, .13*u*u*(3-2*u)]
                        q = self.model.ik(p, goal[:3, :3], q)
                        if np.max(abs(q-lift[-1])) > .15:
                            raise Rejected('抬升逆解不连续')
                        lift.append(q)
                    lift = np.array(lift)
                    planner.certify(lift)
                    dt = retime(lift, .08, planner.vmax, planner.amax)
                    self.report.update(rank=rank, goal=goal.tolist())
                    return (path, max(ns, 60_000_000)), (lift, dt)
                except ValueError as exc:
                    self.get_logger().warning(f'跳过候选 {rank}，{exc}')
            raise ValueError('没有通过自碰撞和抬升检查的轨迹')
        finally:
            planner.p.destroy()

    def move(self, path, ns):
        if self.state['moving'] or max(abs(path[0]-self.state['q'])) > .01:
            raise RuntimeError('轨迹起点已变化')
        msg = trajectory(path, ns, Header())
        # The direct virtual controller interpolates from measured positions at t=0.
        msg.points.pop(0)
        self.arm.publish(msg)
        self.until(lambda: self.state['moving'], '虚拟控制器未接收轨迹', 3.)
        self.until(lambda: not self.state['moving'], '执行超时', 10.+len(path)*ns*5e-9)
        self.wait(.35)
        if max(abs(path[-1]-self.state['q'])) > .015:
            raise RuntimeError('未到达轨迹终点')

    def run(self):
        initial, record, center = self.observe()
        approach, lift = self.plan(initial, record, center)
        # Discard queued status after GPU planning, then check new joint feedback.
        self.state = None
        self.until(lambda: self.state is not None, '无关节反馈')
        self.wait(.15)
        if abs(self.state['grip']) > .001:
            raise RuntimeError('规划期间夹爪状态已改变')
        self.get_logger().info('执行接近、直插和闭爪')
        self.move(*approach)
        self.fingers.publish(Bool(data=True))
        self.wait(.8)
        if len(self.state['contacts']) != 2:
            raise RuntimeError('未检测到双指接触，取消抬升')
        self.get_logger().info('已双指接触，开始抬升')
        self.move(*lift)
        # Object ground truth is used only to evaluate the outcome.
        start = self.state['time']
        minimum = float('inf')
        while self.state['time']-start < 1.5:
            self.wait(.025)
            if len(self.state['contacts']) != 2:
                raise RuntimeError('保持阶段失去双指接触')
            minimum = min(minimum, self.state['object_position'][2])
        height = minimum-self.cfg['table_size'][2]-.075
        self.report.update(lift_m=height, hold_s=self.state['time']-start)
        if height < .10:
            raise RuntimeError('能量单元未稳定抬高 10 cm')
        self.report['success'] = True


def main():
    rclpy.init()
    node = AutoPick()
    try:
        node.run()
    except Exception as exc:
        node.report['error'] = str(exc)
        raise
    finally:
        report = json.dumps(node.report, ensure_ascii=False)
        print('VISION_PICK_RESULT '+report, flush=True)
        if node.dest:
            dest = Path(node.dest)
            dest.mkdir(exist_ok=True, parents=True)
            (dest/'result.json').write_text(report+'\n', encoding='utf-8')
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
