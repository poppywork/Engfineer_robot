"""A single writer owns round transitions. Long GPU and disk work stays off the ROS loop."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import monotonic
import traceback

from ament_index_python.packages import get_package_prefix, get_package_share_directory
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.executors import ExternalShutdownException
from rclpy.time import Time
from rclpy.clock import Clock, ClockType
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Int32, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
import yaml

from grasp_control.srv import Segment
from grasp_generation.frames import base_from_cloud, config_path
from grasp_generation.generator import Generator, process, validate
from motion_planning.node import read_joints
from motion_planning.planner import Planner, Rejected
from motion_planning.robot import NAMES, TCP
from .records import Round
from .view import View, NS


def params(package, filename, node):
    f = Path(get_package_share_directory(package))/'config'/filename
    return yaml.safe_load(f.read_text())[node]['ros__parameters']


def run_plan(planner, record, q, config):
    if record.base is None:
        raise ValueError('缺少拍摄时刻的相机 TF，请标定后重新识别')
    indices = [record.selected] + [i for i in range(len(record.kept)) if i != record.selected]
    failures = []
    for i in indices[:config['max_candidates']]:
        goal = record.base @ record.kept[i]
        try:
            pre, a, b, joined, dt = planner.plan(q, goal, config['retreat_m'])
        except Rejected as exc:
            failures.append(str(exc))
            continue
        # FK at the published timestamps (certify() also interpolates between samples).
        fk = []
        for pos in range(0, len(joined), 32):
            k = planner.p.compute_kinematics(planner.state(np.ascontiguousarray(joined[pos:pos+32])))
            fk.append(k.tool_poses.to_dict()[TCP].get_matrix().reshape(-1, 4, 4).cpu().numpy()[:, :3, 3].copy())
        return dict(rank=i+1, frame='base_link', pregrasp=pre, goal=goal, joint_names=NAMES,
                    start=q, approach=a, insertion=b, positions=joined, dt_ns=int(dt),
                    tcp_xyz=np.concatenate(fk), self_collision=True, environment_collision=False)
    raise ValueError(f'{len(failures)} 个候选均未通过，{failures[-1] if failures else "无候选"}')


class Controller(Node):
    planning_urdf = None

    def __init__(self):
        super().__init__('grasp_coordinator')
        self.cfg = params('yolo', 'inference.yaml', 'realtime_inference')
        self.gg = params('grasp_generation', 'node.yaml', 'grasp_generation')
        self.mp = params('motion_planning', 'node.yaml', 'motion_planning')
        self.source = self.declare_parameter('source', 'auto').value
        self.gripper_file = config_path(self)
        prefix = Path(get_package_prefix('grasp_control'))
        root = prefix.parent if prefix.name == 'install' else prefix.parents[1]
        self.dest = Path(self.declare_parameter('save_root', '').value or root/'data/grasp_records').expanduser().resolve()
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.view = View(self)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.generator = self.planner = self.loaded = self.planner_config = None
        self.index = 0
        self.record = None
        self.stage = ''
        self.future = None
        self.history = deque(maxlen=3000)
        self.live_at = -100.
        self.note = '点击识别分割，采集新的一帧'
        self.client = self.create_client(Segment, NS+'segment')
        self.status_pub = self.create_publisher(String, NS+'status',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(JointState, '/joint_states', self.joints, qos_profile_sensor_data)
        self.create_subscription(Image, NS+'live', self.live, qos_profile_sensor_data)
        self.create_subscription(Int32, NS+'select', self.select, 1)
        for action in ['recognize', 'plan', 'preview', 'save', 'clear']:
            self.create_service(Trigger, NS+action, self.callback(action))
        # UI heartbeats and timeout handling must continue if the simulator slows or pauses.
        self.ui_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(.03, self.tick, clock=self.ui_clock)
        self.create_timer(.35, self.status, clock=self.ui_clock)
        self.get_logger().info(f'抓取控制就绪，保存目录 {self.dest}')

    def live(self, msg):
        self.live_at = monotonic()

    def joints(self, msg):
        if not set(msg.name).intersection(NAMES):
            return
        try:
            q = read_joints(msg)
        except ValueError:
            self.history.clear()
            return
        stamp = Time.from_msg(msg.header.stamp).nanoseconds or self.get_clock().now().nanoseconds
        self.history.append((stamp, q))

    def feedback(self, when=None):
        if not self.history:
            return None
        if when is None:
            when = self.get_clock().now().nanoseconds
            stamp, q = self.history[-1]
        else:
            stamp, q = min(self.history, key=lambda v: abs(v[0]-when))
        if abs(stamp-when)*1e-9 > self.mp['joint_timeout_s']:
            return None
        return dict(stamp_ns=stamp, names=NAMES, position=q)

    def status(self):
        r = self.record
        available = monotonic()-self.live_at < 2.
        ready = self.client.service_is_ready()
        src = '奥比中光 RGB-D' if self.source == 'auto' else 'RGB-D 回放'
        camera = '等待相机' if not available else ('在线' if ready else '加载 YOLO')
        state = '关节在线' if self.feedback() else '无关节反馈 · 示意姿态'
        if r and r.header:
            state += '   |   '+('基座已配准' if r.base is not None else '未配准 · 独立展示')
        data = dict(id=self.index, status=self.note, feedback=state, camera_status=f'{src}   /   {camera}',
                    camera=ready and available, active=r is not None, busy=bool(self.stage), stage=self.stage,
                    has_frame=bool(r and r.cloud is not None), planned=bool(r and r.plan),
                    points=len(r.cloud.xyz) if r and r.cloud is not None else 0,
                    raw=len(r.raw) if r else 0, kept=len(r.kept) if r else 0,
                    rank=r.selected+1 if r and r.kept else 0, score=r.scores[r.selected] if r and r.kept else 0.,
                    path=r.saved if r else '', focus=self.view.focus)
        self.update_status(data)
        self.status_pub.publish(String(data=json.dumps(data, ensure_ascii=False)))

    def update_status(self, data):
        pass

    def select(self, msg):
        r = self.record
        if self.stage or not r or not 1 <= msg.data <= len(r.kept):
            return
        if r.selected != msg.data-1:
            r.selected = msg.data-1
            if r.plan:
                self.view.show('path', [])
                r.times.pop('plan', None)
                r.plan = None
                r.planning = '切换候选后需重新规划'
            r.saved = ''
            self.view.select(r)
            self.note = f'已选第 {msg.data} 个抓取，规划时优先尝试'
            self.status()

    def callback(self, action):
        def handle(request, response):
            if self.stage:
                response.message = '正在处理，未开启新任务'
                return response
            try:
                self.command(action)
                response.success = True
            except Exception as exc:
                self.fail(exc)
            self.status()
            response.message = self.note
            return response
        return handle

    def command(self, action):
        r = self.record
        if action == 'clear':
            self.record = None
            self.view.clear()
            self.note = '已清空显示，保存文件不受影响'
        elif action == 'recognize':
            self.index += 1
            self.record = r = Round(self.index, self.source, {})
            self.view.clear()
            self.stage = 'segment'
            self.started = monotonic()
            config = json.loads(self.gripper_file.read_text())
            validate(config)
            r.gripper = config
            if not self.client.service_is_ready():
                raise RuntimeError('相机服务未就绪')
            self.note = '正在获取新帧并分割目标…'
            self.future = self.client.call_async(Segment.Request(round_id=self.index))
        elif not r or r.cloud is None:
            raise ValueError('请先识别分割')
        elif action == 'save':
            self.stage = 'save'
            self.note = '正在保存本轮数据…'
            self.future = self.pool.submit(r.export, self.dest)
        elif action == 'plan':
            if not r.kept:
                raise ValueError('本轮没有抓取候选')
            self.stage = 'plan'
            r.plan = None
            r.saved = ''
            r.times.pop('plan', None)
            self.view.show('path', [])
            missing = []
            if r.base is None:
                missing.append('拍摄时刻的标定 TF')
            if self.feedback() is None:
                missing.append('实时关节反馈')
            if missing:
                raise ValueError('缺少'+'和'.join(missing)+'，补齐后重新识别')
            self.started = monotonic()
            self.stage = 'prepare'
            self.note = '正在检查规划起点…' if self.planner else '正在加载 cuRobo，首次预热可能需要约一分钟'
            self.future = self.pool.submit(self.prepare, r.gripper)
        elif action == 'preview':
            if not r.plan:
                raise ValueError('请先完成本轮规划')
            self.stage = 'preview'
            self.note = '播放轨迹中，仅驱动 RViz 模型'
            self.started = monotonic()

    def generate(self, r):
        if self.loaded != r.gripper:
            self.generator = Generator(r.gripper)
            self.loaded = r.gripper
        xyz = r.cloud.xyz
        poses, scores = self.generator.infer(xyz, self.gg['samples'])
        raw, kept, filtered = process(xyz, poses, scores, r.gripper,
            r.base[:3, :3] if r.base is not None else None, self.gg['min_inside_points'])
        # process returns a stable confidence ordering. Retain scores for raw poses too.
        ranked = {}
        for t, score in zip(poses, scores):
            if np.isfinite(score):
                ranked.setdefault(t.astype(float).tobytes(), []).append(float(score))
        for duplicate in ranked.values():
            duplicate.sort()
        return raw, [ranked[p.tobytes()].pop() for p in raw], kept, filtered

    def prepare(self, gripper):
        if self.planner is not None and self.planner_config != gripper:
            self.planner.p.destroy()
            self.planner = None
        if self.planner is None:
            directory = Path(get_package_share_directory('motion_planning'))/'config'
            planner = Planner(directory, gripper, self.mp['cuda_graph'], urdf_xml=self.planning_urdf)
            try:
                planner.p.warmup(enable_graph=False, num_warmup_iterations=1)
            except Exception:
                planner.p.destroy()
                raise
            self.planner = planner
            self.planner_config = gripper

    def plan_round(self, record, q):
        return run_plan(self.planner, record, q, self.mp)

    def advance(self, result):
        r = self.record
        if self.stage == 'segment':
            r.ingest(result, self.cfg)
            r.times['segment'] = round(1000*(monotonic()-self.started), 2)
            r.capture_joints = self.feedback(Time.from_msg(r.header.stamp).nanoseconds)
            try:
                r.base = base_from_cloud(self.tf, r.header)
            except TransformException:
                r.base = None
            self.view.snapshot(r)
            if len(r.cloud.xyz) < self.gg['min_cloud_points']:
                self.note = r.outcome = '未识别到目标，可保存本轮' if not r.mask.any() else '目标深度点不足，可保存本轮'
            else:
                self.note = '点云已冻结，正在生成抓取位姿…'
                self.stage = 'generate'
                self.started = monotonic()
                self.future = self.pool.submit(self.generate, r)
                return
        elif self.stage == 'generate':
            r.raw, r.raw_scores, r.kept, r.scores = result
            r.times['generate'] = round(1000*(monotonic()-self.started), 2)
            self.view.select(r)
            self.note = r.outcome = '本轮已冻结，金色为当前抓取，蓝色为其他候选' if r.kept else '没有通过过滤的抓取，可保存本轮'
        elif self.stage == 'prepare':
            feedback = self.feedback()
            if not feedback:
                raise ValueError('关节反馈已过期')
            self.stage = 'plan'
            self.note = '正在规划接近和直插轨迹…'
            self.future = self.pool.submit(self.plan_round, r, feedback['position'])
            self.plan_stamp = feedback['stamp_ns']
            return
        elif self.stage == 'plan':
            feedback = self.feedback()
            if not feedback or np.max(abs(feedback['position']-result['start'])) > .01:
                raise ValueError('关节信息过期或起点已变化，请重新规划')
            result['start_stamp_ns'] = self.plan_stamp
            r.times['plan'] = round(1000*(monotonic()-self.started), 2)
            r.selected = result['rank']-1
            self.view.select(r)
            self.view.path(result)
            r.plan = result
            self.note = r.planning = f'候选 #{r.selected+1} 规划完成，仅检查自碰撞'
        elif self.stage == 'save':
            r.saved = result
            self.get_logger().info('已保存 '+result)
            self.note = '保存完成，目录见面板底部'
        self.stage = ''

    def fail(self, exc):
        self.note = str(exc) or type(exc).__name__
        self.get_logger().error(f'{self.stage} {self.note}')
        if self.stage in ('segment', 'generate'):
            self.record.outcome = self.note
        elif self.stage in ('plan', 'prepare'):
            self.record.planning = self.note
        self.stage = ''
        self.future = None

    def display_opening(self, opening):
        return opening

    def tick(self):
        try:
            if self.stage == 'segment' and monotonic()-self.started > 15.:
                self.client.remove_pending_request(self.future)
                raise TimeoutError('分割请求超时，请检查相机')
            if self.future is not None and self.future.done():
                f, self.future = self.future, None
                self.advance(f.result())
                self.status()
            r = self.record
            joint = self.feedback()
            q = joint['position'] if joint else [0., .8, -1.2, 0., .4, 0.]
            if self.stage == 'preview':
                rows = r.plan['positions']
                u = (monotonic()-self.started)*1e9/r.plan['dt_ns']
                i = min(int(u), len(rows)-2)
                q = rows[i]+min(1., u-i)*(rows[i+1]-rows[i])
                if u >= len(rows)-1:
                    self.stage = ''
                    self.note = '预览结束，恢复机械臂显示'
                    self.status()
            opening = r.gripper.get('open', {}).get('joint_gripper_up', 0.) if r and r.gripper else 0.
            self.view.joints(q, self.display_opening(opening))
        except Exception as exc:
            self.get_logger().debug(traceback.format_exc())
            self.fail(exc)
            self.status()


def main(controller_type=Controller):
    rclpy.init()
    node = controller_type()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.pool.shutdown(wait=True)
        if node.planner is not None:
            node.planner.p.destroy()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
