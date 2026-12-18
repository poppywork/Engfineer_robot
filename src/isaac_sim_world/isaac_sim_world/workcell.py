"""Isaac-only execution adapter for the grasp_control workcell."""
import json
from pathlib import Path
from time import monotonic

from ament_index_python.packages import get_package_share_directory
import numpy as np
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool, Header, String
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory

from grasp_workcell.controller import Controller, main
from grasp_workcell.view import NS
from grasp_generation.generator import Generator
from motion_planning.node import trajectory
from .energy import fit_lying, fit_waist, side_goals
from .model import UNITS
from .mount import robot_xml

ZERO_TOL = .003
WARMUP = {'warmup_yolo': 'YOLO', 'warmup_grasp': 'GraspGenX', 'warmup_plan': 'cuRobo'}


class Workcell(Controller):
    def __init__(self):
        super().__init__()
        self.cfg_world = json.loads(Path(self.declare_parameter('config', '').value).read_text())
        description = Path(get_package_share_directory('rm_description'))
        self.planning_urdf = robot_xml(description/'urdf/engineer_camera.urdf')
        self.arm = self.create_publisher(JointTrajectory, '/isaac_sim/joint_trajectory', 1)
        self.fingers = self.create_publisher(Bool, '/isaac_sim/close_gripper', 1)
        self.stop = self.create_client(Trigger, '/isaac_sim/stop')
        self.create_subscription(String, '/isaac_sim/status', self.receive, 1)
        self.create_service(Trigger, NS+'home', self.callback('home'))
        self.sim = None
        self.target_unit = None
        self.confirmed = False
        self.used = False
        self.stage = 'warmup_yolo'
        self.note = '正在初始化抓取系统'
        self.create_subscription(String, '/isaac_sim/yolo_error', self.yolo_failed,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def yolo_failed(self, msg):
        if self.stage == 'warmup_yolo':
            self.fail(RuntimeError(msg.data))
            self.status()

    def warm_generator(self):
        # Run the same sampler and discriminator as recognition, without taking a round.
        gripper = json.loads(self.gripper_file.read_text())
        generator = Generator(gripper)
        rng = np.random.default_rng(0)
        angle = rng.uniform(0, 2*np.pi, 8192)
        z = rng.uniform(-.075, .075, len(angle))
        radius = np.where(z > .035, .0475, np.where(z < -.04, .04, .03))
        points = np.column_stack((radius*np.cos(angle), radius*np.sin(angle), z+.40))
        generator.infer(points, self.gg['samples'])
        return generator, gripper

    def warm_planner(self):
        import torch
        self.prepare(self.loaded)
        torch.cuda.synchronize()

    def startup(self):
        if self.stage == 'warmup_yolo' and self.client.service_is_ready():
            self.stage = 'warmup_grasp'
            self.future = self.pool.submit(self.warm_generator)
        elif self.stage == 'warmup_feedback':
            if not self.client.service_is_ready() or monotonic()-self.live_at >= 2.:
                self.note = '预热完成，等待相机上线'
            elif not self.online() or self.feedback() is None:
                self.note = '预热完成，等待仿真关节反馈'
            else:
                self.stage = ''
                self.note = '请点击回到初始位姿，确认六轴归零并张爪'
                self.get_logger().info('模型预热完成，相机和关节反馈已就绪')
                self.status()

    def receive(self, msg):
        state = json.loads(msg.data)
        if self.sim and state['time'] < self.sim['time']:
            self.confirmed = False
        if not self.sim or state['time'] != self.sim['time']:
            self.last_update = monotonic()
        self.sim = state
        if not self.stage and not self.at_zero():
            self.confirmed = False

    def online(self):
        return bool(self.sim and monotonic()-self.last_update < 2.
                    and self.sim['demo'] in ('idle', 'stopped')
                    and self.arm.get_subscription_count() and self.fingers.get_subscription_count())

    def at_zero(self):
        return (self.online() and not self.sim['moving'] and abs(self.sim['grip']) < .001
                and np.max(np.abs(self.sim['q'])) < ZERO_TOL and np.max(np.abs(self.sim['velocity'])) < .015)

    def update_status(self, data):
        initializing = self.stage.startswith('warmup_')
        data.update(system_ready=not initializing, warmup_failed=self.stage == 'warmup_failed')
        if self.stage in WARMUP:
            current = list(WARMUP).index(self.stage)
            data['status'] = '\n'.join(
                f'{name}   ' + ('已完成' if i < current else '正在预热…' if i == current else '等待中')
                for i, name in enumerate(WARMUP.values()))
        ready = bool(self.confirmed and self.at_zero())
        data.update(simulation=True, at_zero=ready, can_execute=ready and not self.used,
                    can_home=not initializing and self.online() and not self.sim['moving'],
                    camera_status='Isaac RGB-D   /   '+('在线' if data['camera'] else '正在连接'),
                    feedback='六轴已归零 · 夹爪张开' if ready else
                    ('仿真关节在线' if self.online() else '等待仿真反馈'))

    def display_opening(self, opening):
        return self.sim['grip'] if self.sim else 0.

    def command(self, action):
        if action == 'home':
            if not self.online() or self.sim['moving']:
                raise ValueError('请等待仿真就绪并停止运动')
            self.confirmed = False
            self.record = None
            self.view.clear()
            self.fingers.publish(Bool(data=False))
            self.phase('opening', '张开夹爪，准备回零')
            return
        if action in ('recognize', 'plan') and not (self.confirmed and self.at_zero()):
            raise ValueError('请先点击回到初始位姿并等待归零确认')
        if action == 'plan' and self.used:
            raise ValueError('该轮已执行，请重新识别')
        if action == 'recognize':
            self.used = False
        if action == 'preview':
            raise ValueError('仿真模式直接显示实际关节反馈')
        super().command(action)

    def generate(self, r):
        if r.base is None or not r.capture_joints:
            raise ValueError('缺少拍摄时刻的 TF 或关节反馈')
        if np.max(abs(r.capture_joints['position'])) >= ZERO_TOL:
            raise ValueError('拍摄时机械臂未归零')
        xyz = r.cloud.xyz @ r.base[:3, :3].T + r.base[:3, 3]
        cfg = self.cfg_world
        table, base = cfg['table_size'], cfg['base_position']
        lying = len(xyz) and np.percentile(xyz[:, 2], 99)+base[2]-table[2] < .12
        if lying:
            center, frame = fit_lying(xyz, table, base)
        else:
            center, frame = fit_waist(xyz, table, base), None
        if self.sim and self.sim.get('units'):
            positions = {name: np.asarray(item['position'][:2]) - base[:2]
                         for name, item in self.sim['units'].items()}
        else:
            positions = {name: np.asarray(cfg[key][:2]) - base[:2]
                         for name, key in UNITS if cfg.get(key) is not None}
        if not positions:
            raise ValueError('场景中没有能量单元')
        self.target_unit = min(positions, key=lambda name: np.linalg.norm(positions[name]-center[:2]))
        raw, scores, kept, filtered = super().generate(r)
        goals = list(side_goals([r.base @ p for p in kept], center,
                                r.gripper['fingertip'][2], cfg.get('return_grasp_depth', .125), frame))
        inverse = np.linalg.inv(r.base)
        self.get_logger().info(f'YOLO {r.confidence:.3f}，{self.target_unit}，中心 {center.round(4)}，候选 {len(goals)}')
        return raw, scores, [inverse @ g for _, g in goals], [filtered[i-1] for i, _ in goals]

    def plan_round(self, record, q):
        result = super().plan_round(record, q)
        result['dt_ns'] = max(60_000_000, result['dt_ns'])
        # Certify both directions before closing. No intermediate lift or scene obstacles.
        back, dt = self.planner.to_zero(result['positions'][-1])
        result.update(return_positions=back, return_dt_ns=dt)
        return result

    def home_path(self, q):
        config = json.loads(self.gripper_file.read_text())
        self.prepare(config)
        return self.planner.to_zero(q)

    def advance(self, result):
        stage = self.stage
        if stage == 'warmup_grasp':
            self.generator, self.loaded = result
            self.stage = 'warmup_plan'
            self.future = self.pool.submit(self.warm_planner)
            return
        if stage == 'warmup_plan':
            self.stage = 'warmup_feedback'
            self.note = '预热完成，检查相机和关节反馈'
            return
        if stage == 'home_plan':
            self.move('homing', '正在回到六轴零位', *result)
            return
        super().advance(result)
        if stage == 'plan':
            if not (self.confirmed and self.at_zero()):
                raise ValueError('规划期间零位状态已变化')
            self.used, self.confirmed = True, False
            self.move('approach', '执行预抓取和直插', result['positions'], result['dt_ns'])

    def phase(self, stage, note, timeout=8.):
        self.stage, self.note = stage, note
        self.get_logger().info(note)
        self.deadline = self.sim["time"] + timeout
        self.settled = None

    def move(self, stage, note, path, dt):
        if not self.online() or self.sim['moving'] or max(abs(path[0]-self.sim['q'])) > .01:
            raise ValueError('关节反馈不可用或轨迹起点已变化')
        msg = trajectory(path, dt, Header())
        msg.points.pop(0)
        self.target, self.ack = path[-1], False
        self.phase(stage, note, 3.+len(path)*dt*1e-9)
        self.arm.publish(msg)

    def arrived(self):
        if self.sim['moving']:
            self.ack = True
            return False
        if not self.ack:
            return False
        tol = .012 if self.stage == 'approach' else ZERO_TOL
        return max(abs(self.target-self.sim['q'])) < tol and np.max(np.abs(self.sim['velocity'])) < .015

    def stable(self, condition, duration=.20):
        if not condition:
            self.settled = None
        elif self.settled is None:
            self.settled = self.sim['time']
        return self.settled is not None and self.sim['time']-self.settled >= duration

    def motion(self):
        if not self.online() or self.sim["time"] > self.deadline:
            raise TimeoutError(f'{self.note}，反馈中断或动作超时')
        units = self.sim['units']
        touched = {name: item['contacts'] for name, item in units.items() if item['contacts']}
        both = len(touched) == 1 and len(touched.get(self.target_unit, [])) == 2
        opened = abs(self.sim['grip']) < .001 and not touched
        if self.stage == 'opening' and self.stable(opened):
            q = np.array(self.sim['q'])
            if self.at_zero():
                self.move('homing', '确认六轴零位', np.stack([q, np.zeros(6)]), 350_000_000)
            else:
                self.phase('home_plan', 'cuRobo 正在规划回零')
                self.future = self.pool.submit(self.home_path, q)
        elif self.stage == 'homing' and self.stable(self.arrived() and self.at_zero()):
            self.confirmed = True
            self.phase('', '六轴已归零，点击识别分割')
        elif self.stage == 'approach' and self.stable(self.arrived()):
            self.fingers.publish(Bool(data=True))
            self.phase('closing', '正在闭爪，确认双指接触')
        elif self.stage == 'closing' and self.stable(both, .35):
            plan = self.record.plan
            self.move('returning', '双指已接触，保持夹紧回零', plan['return_positions'], plan['return_dt_ns'])
        elif self.stage == 'returning':
            if not both:
                raise RuntimeError('回零途中夹持丢失')
            if self.stable(self.arrived()):
                self.fingers.publish(Bool(data=False))
                self.phase('releasing', '已到达六轴零位，正在松爪')
        elif self.stage == 'releasing' and self.stable(opened and self.at_zero()):
            self.confirmed = True
            self.record.planning = '完成抓取、夹紧回零和松爪'
            self.phase('', self.record.planning)

    def tick(self):
        if self.stage in ('warmup_yolo', 'warmup_feedback'):
            try:
                self.startup()
            except Exception as exc:
                self.fail(exc)
        if self.stage in ('opening', 'homing', 'approach', 'closing', 'returning', 'releasing'):
            try:
                self.motion()
            except Exception as exc:
                self.fail(exc)
        super().tick()

    def fail(self, exc):
        if self.stage.startswith('warmup_'):
            if self.stage != 'warmup_failed':
                name = WARMUP.get(self.stage, '工作台')
                self.note = f'{name} 预热失败：{str(exc) or type(exc).__name__}'
                self.get_logger().error(self.note)
                self.stage = 'warmup_failed'
                self.future = None
            return
        if self.stage in ('opening', 'homing', 'approach', 'closing', 'returning', 'releasing'):
            self.confirmed = False
            if self.stop.service_is_ready():
                self.stop.call_async(Trigger.Request())
        super().fail(exc)


if __name__ == '__main__':
    main(Workcell)
