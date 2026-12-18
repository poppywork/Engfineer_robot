"""cuRoboV2-Fast with self-collision only, using the original URDF sphere radii."""
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from .robot import NAMES, TCP, robot_config


class Rejected(ValueError):
    """A candidate that should be skipped without publishing either segment."""


def pregrasp(goal, distance):
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError('预抓取距离必须为正数')
    result = goal.copy()
    result[:3, 3] -= distance * goal[:3, 2]
    return result


def check_path(poses, goal, distance, tolerance=.002, angle=.02):
    relative = poses[:, :3, 3] - goal[:3, 3]
    axis = goal[:3, 2]
    progress = relative @ axis
    deviation = np.linalg.norm(relative - np.outer(progress, axis), axis=1)
    retreat = np.maximum.accumulate(progress) - progress
    rotation = Rotation.from_matrix(poses[:, :3, :3] @ goal[:3, :3].T).magnitude()
    if (not np.isfinite(poses).all() or max(deviation.max(), retreat.max(),
            -distance-progress.min(), progress.max(), np.linalg.norm(relative[-1]),
            np.linalg.norm(relative[0] + distance*axis)) > tolerance or rotation.max() > angle):
        raise Rejected(f'直插偏差过大，横向 {deviation.max()*1000:.2f} mm，'
                       f'回退 {retreat.max()*1000:.2f} mm，姿态 {rotation.max():.4f} rad')


def retime(q, dt, vmax, amax):
    # Use one time step for both segments, including the join and rest endpoints.
    delta = np.diff(q, axis=0)
    acceleration = np.diff(np.pad(delta, ((1, 1), (0, 0))), axis=0)
    interval = max(dt, np.max(abs(delta) / vmax), np.sqrt(np.max(abs(acceleration) / amax)))
    if not np.isfinite(interval) or interval <= 0:
        raise Rejected('无效的轨迹时间间隔')
    return int(np.ceil(interval*1e9))


def segment(result, fallback_dt):
    if result is None or not result.success.any().item():
        raise Rejected('求解失败')
    js = result.interpolated_trajectory
    q = js.position.detach().cpu().numpy().copy()
    while q.ndim > 2 and q.shape[0] == 1:
        q = q[0]
    names = list(js.joint_names or NAMES)
    if q.ndim != 2 or q.shape[1] != len(NAMES) or sorted(names) != NAMES:
        raise Rejected('轨迹关节顺序或维度异常')
    end = result.interpolated_last_tstep
    n = len(q) if end is None else int(end.item())
    dt = float(js.dt if js.dt is not None else fallback_dt)
    if not 2 <= n <= len(q) or not np.isfinite(q[:n]).all() or not np.isfinite(dt) or dt <= 0:
        raise Rejected('轨迹长度、数值或时间间隔异常')
    return q[:n, [names.index(name) for name in NAMES]], dt


class Planner:
    def __init__(self, directory, gripper, cuda_graph=True, urdf_xml=None):
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        with TemporaryDirectory() as temp:
            robot = robot_config(directory, temp, gripper, urdf_xml)
            cfg = MotionPlannerCfg.create(
                robot=robot, scene_model=None, collision_cache=None, self_collision_check=True,
                num_ik_seeds=16, num_trajopt_seeds=4, use_cuda_graph=cuda_graph,
                ik_optimizer_configs=['ik/particle_ik.yml', 'ik/lbfgs_ik.yml'],
                position_tolerance=.001, orientation_tolerance=.01)
            self.p = MotionPlanner(cfg)
        if (self.p.scene_collision_checker is not None or list(self.p.joint_names) != NAMES
                or list(self.p.tool_frames) != [TCP]):
            raise RuntimeError('规划场景、关节或末端配置错误')
        topo = self.p.kinematics.get_self_collision_config()
        self.pairs = topo.collision_pairs.long()
        self.padding = topo.sphere_padding.flatten()
        if not self.pairs.numel():
            raise RuntimeError('缺少自碰撞检测对')
        limits = self.p.kinematics.get_joint_limits()
        self.lower, self.upper = limits.position.cpu().numpy()
        self.vmax = limits.velocity[1].cpu().numpy()
        self.amax = limits.acceleration[1].cpu().numpy()

    def state(self, q):
        import torch
        from curobo.types import JointState
        data = torch.as_tensor(q, device='cuda', dtype=torch.float32).reshape(-1, len(NAMES))
        return JointState.from_position(data, joint_names=NAMES)

    def certify(self, q):
        """Resample joints, recompute FK and check sphere pairs on the GPU."""
        import torch
        if (not np.isfinite(q).all() or np.any(q < self.lower-1e-6)
                or np.any(q > self.upper+1e-6)):
            raise Rejected('无效关节值或超出关节限位')
        steps = np.ceil(np.abs(np.diff(q, axis=0)).max(axis=1) / .01).astype(int).clip(min=1)
        if steps.sum() > 10000:
            raise Rejected('轨迹过长')
        dense = np.vstack([np.linspace(a, b, n, endpoint=False)
                           for a, b, n in zip(q, q[1:], steps)] + [q[-1:]])
        matrices = []
        i, j = self.pairs.T
        for start in range(0, len(dense), 32):
            chunk = dense[start:start+32]
            result = self.p.compute_kinematics(self.state(chunk))
            s = result.robot_spheres.reshape(len(chunk), -1, 4)
            r = s[..., 3] + self.padding
            d = torch.linalg.vector_norm(s[:, i, :3]-s[:, j, :3], dim=-1)
            if not torch.isfinite(s).all() or (d < r[:, i]+r[:, j]-1e-6).any():
                raise Rejected('自碰撞复检失败')
            matrices.append(result.tool_poses.to_dict()[TCP].get_matrix().reshape(-1, 4, 4).cpu().numpy().copy())
        return np.concatenate(matrices)

    def solve(self, matrix, state):
        from curobo.types import GoalToolPose, Pose
        quat = Rotation.from_matrix(matrix[:3, :3]).as_quat()
        target = Pose.from_list([*matrix[:3, 3], *quat[[3, 0, 1, 2]]])
        goal = GoalToolPose.from_poses({TCP: target}, ordered_tool_frames=[TCP], num_goalset=1)
        solution = self.p.plan_pose(goal, state, max_attempts=3)
        q, dt = segment(solution, self.p.trajopt_solver.config.interpolation_dt)
        return solution, q, dt

    def to_zero(self, initial):
        """Joint-space homing. Recheck the exact end point and retime before execution."""
        initial = np.asarray(initial, dtype=float)
        zero = np.zeros(len(NAMES))
        self.certify(np.stack([initial, initial]))
        if abs(initial).max() < .002:
            path, dt = np.stack([initial, zero]), .25
        else:
            result = self.p.plan_cspace(self.state(zero), self.state(initial), max_attempts=4)
            path, dt = segment(result, self.p.trajopt_solver.config.interpolation_dt)
            if abs(path[0]-initial).max() > .01 or abs(path[-1]).max() > .01:
                raise Rejected('回零规划端点不匹配')
            path[0], path[-1] = initial, zero
        self.certify(path)
        return path, retime(path.astype(float), max(dt, .075), self.vmax, self.amax)

    def plan(self, initial, goal, distance):
        from curobo.types import ToolPoseCriteria
        from curobo._src.state.state_joint_trajectory_ops import get_joint_state_at_horizon_index
        pre = pregrasp(goal, distance)
        self.certify(initial[None, :])
        self.p.reset_seed()
        result, first, dt1 = self.solve(pre, self.state(initial))
        end = self.p.kinematics.get_active_js(get_joint_state_at_horizon_index(result.js_solution, -1).squeeze(0))
        try:
            linear = ToolPoseCriteria.linear_motion(axis='z', non_terminal_scale=1.,
                                                    project_distance_to_goal=True)
            self.p.update_tool_pose_criteria({TCP: linear})
            _, second, dt2 = self.solve(goal, end)
        finally:
            self.p.update_tool_pose_criteria({TCP: ToolPoseCriteria()})
        if (np.max(abs(initial-first[0])) > .01 or np.max(abs(second[0]-first[-1])) > .01):
            raise Rejected('轨迹起点或衔接处不连续')
        first[0] = initial
        second[0] = first[-1]
        self.certify(first)
        check_path(self.certify(second), goal, distance)
        joined = np.vstack([first, second[1:]])
        ns = retime(joined.astype(float), max(dt1, dt2), self.vmax, self.amax)
        return pre, first, second, joined, ns
