"""Persist review decisions independently from immutable model output."""
from collections import Counter
import hashlib
import json
from itertools import combinations
from math import comb

import numpy as np

from .cli import save


def validate_screen(auto, name):
    """Only valid two-endpoint records may enter a new review queue."""
    reasons, ik = auto['reason'], auto['ik']
    expected = {'collision':(-1,-1), 'ik_pre':(0,-1), 'ik_grasp':(1,0), 'review':(1,1)}
    if (ik.shape != (len(reasons),2) or not np.isin(reasons,list(expected)).all()
            or any(not np.all(ik[reasons==reason] == pair) for reason,pair in expected.items())):
        raise ValueError(f'{name} 筛选原因与两点 IK 记录不一致')


class Review:
    def __init__(self, folder, job):
        self.folder = folder
        self.path = folder/'manual.json'
        self.labels = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.history = []
        self.queue = []
        for name, result in job['results'].items():
            if 'error' in result:
                continue
            with np.load(folder/'auto'/f'{name}.npz') as auto:
                if job.get('ik_stages') == ['pre','grasp']:
                    validate_screen(auto, name)
                indices = np.flatnonzero(auto['reason'] == 'review')
            # No score or rank ordering during review.
            np.random.default_rng(job['workflow']['seed']).shuffle(indices)
            self.queue.extend((name, int(i)) for i in indices)
        self.ids = [f'{name}/{i}' for name,i in self.queue]
        if not set(self.labels) <= set(self.ids) or not set(self.labels.values()) <= {'yes','no','unsure'}:
            raise ValueError('人工标签与自动任务不匹配')

    def pending(self, start=0):
        return next((i for i in [*range(start,len(self.ids)),*range(start)]
                     if self.ids[i] not in self.labels), None)

    def decide(self, index, label):
        if label not in ('yes','no','unsure'):
            raise ValueError('未知标签')
        key = self.ids[index]
        updated = {**self.labels, key:label}
        save(self.path, updated)
        self.history.append((index,self.labels.get(key)))
        self.labels = updated

    def undo(self):
        index, old = self.history[-1]
        updated = self.labels.copy()
        key = self.ids[index]
        if old is None:
            updated.pop(key)
        else:
            updated[key] = old
        save(self.path, updated)
        self.history.pop()
        self.labels = updated
        return index


def collect(folder, job):
    manual = Review(folder,job).labels
    scenes = {}
    hashes = set()
    for key, result in job['results'].items():
        if 'error' in result:
            continue
        with np.load(folder/'auto'/f'{key}.npz') as auto:
            reasons = auto['reason']
            sources = np.array([manual.get(f'{key}/{i}', 'pending') if r == 'review' else r
                                for i,r in enumerate(reasons)])
            # Never export an entirely unreviewed frame as a negative-only example.
            if not np.isin(sources,['yes','no']).any():
                continue
            ids = np.flatnonzero(~np.isin(sources,['pending','unsure']))
            poses = auto['poses'][ids].astype('f')
            checks = auto['ik'][ids] if 'ik' in auto else None
        with np.load(folder/'clouds'/f'{key}.npz') as cloud:
            points = cloud['xyz'].astype('f')
        digest = hashlib.sha256(points.tobytes()).hexdigest()
        if digest in hashes:
            raise ValueError('发现重复点云，请去除重复采集帧')
        hashes.add(digest)
        if not np.isfinite(poses).all() or not np.isfinite(points).all():
            raise ValueError(f'{key} 训练数据有非有限值')
        center = points.mean(0)
        poses[:,:3,3] -= center
        scenes[key] = dict(points=points-center, poses=poses, center=center, ids=ids,
                           labels=(sources[ids]=='yes').astype('f'), sources=sources[ids],
                           group=job['groups'][key])
        if checks is not None:
            scenes[key]['ik'] = checks
        if key in job.get('transforms',{}):
            scenes[key]['T_base_camera'] = np.asarray(job['transforms'][key])
        if 'stamp_ns' in result:
            scenes[key]['stamp_ns'] = result['stamp_ns']
    if not scenes:
        raise ValueError('没有明确的人工标签，请先审核候选')
    return scenes


def split(scenes, fraction, seed):
    groups = sorted({s['group'] for s in scenes.values()})
    if not 0 < fraction < 1 or len(groups) < 2:
        raise ValueError('至少需要两个有人工标签的独立采集组')
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n = max(1,min(len(groups)-1,round(len(groups)*fraction)))
    choices = (combinations(groups,n) if comb(len(groups),n) < 2000 else
               (rng.choice(groups,n,replace=False) for _ in range(2000)))
    classes = {k:set(s['labels'].tolist()) for k,s in scenes.items()}
    for selection in choices:
        val = [k for k,s in scenes.items() if s['group'] in selection]
        train = [k for k in scenes if k not in val]
        if all(set.union(*(classes[k] for k in keys)) == {0.,1.} for keys in (train,val)):
            return {'train':train,'val':val}
    raise ValueError('无法按组划分出均含正负样本的训练集和验证集，请补充审核或调整分组')


def export(folder, job, out):
    import h5py
    scenes = collect(folder,job)
    cfg = job['workflow']
    out.mkdir(parents=True,exist_ok=False)
    save(out/'task.json',job)
    sv = job['gripper']['sweep_volume']
    condition = np.concatenate([sv[k] for k in ('extents','offset','extents2','offset2')]).astype('f')
    # Write observations once, then link each scene into one split without copying the arrays.
    with h5py.File(out/'dataset.h5','x') as db:
        db.create_dataset('condition',data=condition)
        db.attrs['ik_stages'] = ','.join(job.get('ik_stages',['pre','grasp','lift']))
        capture = job.get('capture',{})
        db.attrs['transform_source'] = capture.get('transform_source','legacy')
        if 'positions_rad' in capture:
            db.attrs['joint_source'] = capture['joint_source']
            db.attrs['positions_rad'] = capture['positions_rad']
            db.attrs['urdf_sha256'] = capture['urdf_sha256']
            db.attrs['calibrated'] = capture['calibrated']
        samples = db.create_group('scenes')
        for key, scene in scenes.items():
            g = samples.create_group(key)
            for name, value in scene.items():
                if name == 'group':
                    g.attrs['group'] = value
                else:
                    g.create_dataset(name,data=value.astype('S') if name == 'sources' else value)
        split_keys = split(scenes,cfg['training']['validation_fraction'],cfg['seed'])
        for part, keys in split_keys.items():
            dest = db.create_group(part)
            counts = Counter()
            for key in keys:
                dest[key] = samples[key]
                counts.update(scenes[key]['sources'].tolist())
            print(part,keys,dict(counts))
        save(out/'split.json',split_keys)
    return out/'dataset.h5'
