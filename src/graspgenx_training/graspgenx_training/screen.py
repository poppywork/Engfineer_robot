"""Offline target-only geometry and joint-limited numeric IK. No robot commands."""
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def rigid(matrix):
    a = np.asarray(matrix, dtype=float)
    if (a.shape != (4,4) or not np.isfinite(a).all() or not np.allclose(a[3], [0,0,0,1])
            or not np.allclose(a[:3,:3].T @ a[:3,:3], np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(a[:3,:3]), 1, atol=1e-4)):
        raise ValueError('需要 4×4 刚体变换 T_base_camera，平移单位米')
    return a


def vector(element, key):
    return np.fromstring(element.get(key, '0 0 0'), sep=' ')


def origin(element):
    t = np.eye(4)
    t[:3,3] = vector(element, 'xyz')
    t[:3,:3] = Rotation.from_euler('xyz', vector(element, 'rpy')).as_matrix()
    return t


def gripper_mesh(path, config):
    import trimesh
    robot = ET.parse(path/'gripper.urdf')
    transforms = {'link_6': rigid(config['base_rotation'])}
    q = config['open']['joint_gripper_up']
    for joint in robot.findall('joint'):
        if joint.get('type') != 'prismatic' or joint.find('parent').get('link') != 'link_6':
            raise ValueError('当前仅适配 Engineer 双指夹爪')
        mimic = joint.find('mimic')
        value = q if mimic is None else q*float(mimic.get('multiplier','1'))+float(mimic.get('offset','0'))
        t = origin(joint.find('origin'))
        t[:3,3] += t[:3,:3] @ vector(joint.find('axis'), 'xyz') * value
        transforms[joint.find('child').get('link')] = transforms['link_6'] @ t
    parts = []
    for link in robot.findall('link'):
        for item in link.findall('collision'):
            geo = item.find('geometry/mesh')
            mesh = trimesh.load_mesh(path/geo.get('filename'), process=False)
            mesh.apply_scale(np.fromstring(geo.get('scale','1 1 1'), sep=' '))
            parts.append(mesh.apply_transform(transforms[link.get('name')] @ origin(item.find('origin'))))
    if len(parts) != 3:
        raise ValueError('夹爪碰撞几何不完整')
    return trimesh.util.concatenate(parts)


class Arm:
    """Multi-start damped least squares in the exact planner TCP chain."""
    def __init__(self, directory, gripper):
        from motion_planning.robot import robot_config, NAMES
        with TemporaryDirectory() as temp:
            robot = robot_config(directory, temp, gripper)['robot_cfg']['kinematics']
            tree = ET.parse(robot['urdf_path'])
        chain = [tree.find(f"./joint[@name='{name}']") for name in NAMES + ['tcp_fixed']]
        self.offsets = [origin(j.find('origin')) for j in chain]
        self.axes = [vector(j.find('axis'), 'xyz') for j in chain[:-1]]
        self.limits = np.array([[float(j.find('limit').get(k)) for j in chain[:-1]]
                                for k in ('lower','upper')])

    def forward(self, q):
        pose = np.broadcast_to(np.eye(4), (len(q),4,4)).copy()
        centers, axes = [], []
        for i, axis in enumerate(self.axes):
            pose = pose @ self.offsets[i]
            centers.append(pose[:,:3,3].copy())
            axes.append(pose[:,:3,:3] @ axis)
            pose[:,:3,:3] = pose[:,:3,:3] @ Rotation.from_rotvec(q[:,i,None]*axis).as_matrix()
        pose = pose @ self.offsets[-1]
        directions = np.stack(axes, axis=1)
        linear = np.cross(directions, pose[:,None,:3,3] - np.stack(centers, axis=1))
        return pose, np.concatenate([linear,directions], axis=2).transpose(0,2,1)

    def solve(self, goals, cfg, rng):
        if not len(goals):
            return np.zeros(0, bool)
        n = cfg['num_seeds']
        ids = np.repeat(np.arange(len(goals)), n)
        done = np.zeros(len(goals), bool)
        q = rng.uniform(*self.limits, size=(len(ids),6))
        for _ in range(80):
            pose, jac = self.forward(q)
            dp = goals[ids,:3,3] - pose[:,:3,3]
            dr = Rotation.from_matrix(goals[ids,:3,:3] @ pose[:,:3,:3].transpose(0,2,1)).as_rotvec()
            ok = ((np.linalg.norm(dp,axis=1) <= cfg['position_tolerance_m']) &
                  (np.linalg.norm(dr,axis=1) <= cfg['orientation_tolerance_rad']))
            done[ids[ok]] = True
            active = ~done[ids]
            if not active.any():
                break
            ids, q, jac = ids[active], q[active], jac[active]
            err = np.column_stack([dp,dr])[active,:,None]
            jac[:,3:] *= .2
            err[:,3:] *= .2
            jt = jac.transpose(0,2,1)
            step = np.linalg.solve(jt@jac + .0004*np.eye(6), jt@err)
            q = np.clip(q + np.clip(step[:,:,0], -.35, .35), *self.limits)
        return done


def rank_candidates(poses, scores):
    """Validate GraspGenX outputs without applying the online containment filter."""
    poses = np.asarray(poses, dtype=float)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if not len(scores) or poses.shape != (len(scores),4,4) or not np.isfinite(scores).all():
        raise ValueError('模型输出的位姿或分数无效')
    rot = poses[:,:3,:3]
    if (not np.isfinite(poses).all() or not np.allclose(poses[:,3],[0,0,0,1],atol=1e-5)
            or not np.allclose(rot.transpose(0,2,1) @ rot,np.eye(3),atol=1e-3)
            or not np.allclose(np.linalg.det(rot),1.,atol=1e-3)):
        raise ValueError('候选中存在无效刚体变换')
    order = np.argsort(-scores,kind='stable')
    return poses[order], scores[order]


def screen(points, raw, gripper, job, samples, base, arm):
    """Collision first, then pregrasp and grasp. -1 denotes untested endpoints."""
    base = rigid(base)
    params = job['workflow']
    poses = np.asarray(raw, dtype=float).copy()
    if gripper['symmetric']:
        flip = poses[:,:3,1] @ base[2,:3] < 0
        poses[flip,:3,:2] *= -1
    tcp = poses.copy()
    tcp[:,:3,3] += tcp[:,:3,:3] @ gripper['fingertip']
    tree = cKDTree(points)
    distance = np.empty(len(poses))
    for i,p in enumerate(poses):
        surface = samples @ p[:3,:3].T + p[:3,3]
        bound = tree.query(surface[:12])[0].min()
        distance[i] = min(bound, tree.query(surface[12:],distance_upper_bound=bound)[0].min(initial=np.inf))
    reason = np.where(distance < params['collision']['threshold_m'], 'collision', 'review').astype('U12')
    stage = np.full((len(poses),2), -1, dtype=np.int8)
    goals = base @ tcp
    cfg = params['ik']
    pre = goals.copy()
    pre[:,:3,3] -= cfg['retreat_m'] * goals[:,:3,2]
    rng = np.random.default_rng(params['seed'])
    for k, (name, target) in enumerate((('ik_pre',pre), ('ik_grasp',goals))):
        idx = np.flatnonzero(reason == 'review')
        if not len(idx):
            break
        result = arm.solve(target[idx], cfg, rng)
        stage[idx,k] = result
        reason[idx[~result]] = name
    return dict(poses=poses, tcp=tcp, clearance=distance, ik=stage, reason=reason,
                pre_base=pre, grasp_base=goals)
