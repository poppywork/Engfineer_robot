"""GraspGenX accepts a cloud in metres and open/half-open finger volumes."""
import os
from pathlib import Path

import numpy as np


def validate(config):
    sv = config['sweep_volume']
    for key in ('extents', 'extents2', 'offset', 'offset2'):
        v = np.asarray(sv[key], dtype=float)
        if v.shape != (3,) or not np.isfinite(v).all() or ('extents' in key and np.any(v <= 0)):
            raise ValueError(f'无效的 sweep_volume.{key}')
    if config.get('type', 'parallel_2f') != 'parallel_2f':
        raise ValueError('该夹爪应选择 parallel_2f')
    canonical = np.asarray(config['base_rotation'], dtype=float)
    if (canonical.shape != (4, 4) or not np.isfinite(canonical).all()
            or not np.allclose(canonical[3], [0, 0, 0, 1])
            or not np.allclose(canonical[:3, :3].T @ canonical[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(canonical[:3, :3]), 1.)):
        raise ValueError('无效的 base_rotation')
    if np.shape(config['fingertip']) != (3,) or not np.allclose(config['fingertip'], sv['offset']):
        raise ValueError('请使用向导保存的 fingertip 和 offset')
    if not -.03 <= config['close']['joint_gripper_up'] < config['open']['joint_gripper_up'] <= 0:
        raise ValueError('请检查夹爪开闭方向和行程')


class Generator:
    def __init__(self, config):
        validate(config)
        from graspgenx.utils.checkpoint_io import load_model_cfg
        from graspgenx.grasp_server import GraspGenXSampler
        cp = Path(os.environ['GRASPGENX_CHECKPOINT_DIR'])
        cfg = load_model_cfg(str(cp/'gen'), str(cp/'dis'))
        sv = config['sweep_volume']
        params = dict(extents_open=sv['extents'], offset_open=sv['offset'],
                      extents_mid=sv['extents2'], offset_mid=sv['offset2'],
                      gripper_type=0, fingertip_depth=config['fingertip'][2])
        from graspgenx.x_grippers import make_sweep_volume_gripper_info
        info = make_sweep_volume_gripper_info(**params)
        self.sampler = GraspGenXSampler(cfg, gripper_info=info)

    def infer(self, points, count):
        import torch
        with torch.inference_mode():
            matrices, scores = self.sampler.run_inference(
                np.ascontiguousarray(points, dtype=np.float32), self.sampler,
                grasp_threshold=-1., num_grasps=count, topk_num_grasps=count,
                min_grasps=1, max_tries=1)
        return matrices.cpu().numpy(), scores.cpu().numpy().reshape(-1)


def process(points, matrices, scores, config, base_rotation=None, min_points=5):
    """Rank rigid poses, rectify local Y for symmetric fingers and test containment."""
    sv = config['sweep_volume']
    center = np.asarray(sv['offset'])
    half = .5 * np.asarray(sv['extents'])
    raw, filtered, confidence = [], [], []
    for i in np.argsort(-scores, kind='stable'):
        pose = matrices[i].astype(float, copy=True)
        r = pose[:3, :3]
        if (not np.isfinite(scores[i]) or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-5)
                or not np.allclose(r.T @ r, np.eye(3), atol=1e-3)
                or not np.isclose(np.linalg.det(r), 1, atol=1e-3)):
            continue
        raw.append(pose.copy())
        if (config.get('symmetric', False) and base_rotation is not None
                and (base_rotation @ r[:, 1])[2] < 0):
            r[:, :2] *= -1
        local = (points - pose[:3, 3]) @ r
        inside = np.all(np.abs(local - center) <= half, axis=1)
        if np.count_nonzero(inside) < min_points:
            continue
        # Convert canonical gripper origin to the TCP used by the planner.
        pose[:3, 3] += r @ config['fingertip']
        filtered.append(pose)
        confidence.append(float(scores[i]))
    return raw, filtered, confidence
