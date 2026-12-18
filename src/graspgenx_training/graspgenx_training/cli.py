"""One offline workflow. Import CUDA backends only for the steps that use them."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import subprocess
import unittest

from ament_index_python.packages import get_package_prefix, get_package_share_directory
import numpy as np
import yaml

from .capture import backfill, resolve_frames
from .screen import Arm, gripper_mesh, rank_candidates, screen


def share(package):
    return Path(get_package_share_directory(package))


prefix = Path(get_package_prefix('grasp_generation'))
ROOT = prefix.parent if prefix.name == 'install' else prefix.parents[1]
ASSET = ROOT/'src/grasp_generation/assets/x_grippers/engineer_gripper'
DATA = ROOT/'data/graspgenx_training'


def read(path):
    return yaml.safe_load(path.read_text())


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def prepare(args, folder):
    from grasp_generation.generator import Generator, validate
    import trimesh
    from graspgenx.utils.checkpoint_io import find_latest_checkpoint
    bags = args.bags.resolve()
    names = sorted(p.name for p in bags.glob('frame_*') if (p/'metadata.yaml').is_file())
    if args.frames:
        if not set(args.frames) <= set(names):
            raise ValueError('指定帧不存在')
        names = sorted(set(args.frames))
    if not names:
        raise ValueError(f'未找到单帧 Bag {bags}')
    cfg = read(args.config)
    cfg['ik'].pop('lift_m', None)  # Ignore legacy three-point settings.
    if cfg['ik']['retreat_m'] != 0.08:
        raise ValueError('两点 IK 的预抓取后退距离应为 0.08 米')
    if any(type(x) is not int or x < 1 for x in (cfg['collision']['num_samples'], cfg['ik']['num_seeds'])):
        raise ValueError('表面采样点数和 IK 种子数必须为正整数')
    if not all(np.isfinite(v) and v > 0 for group in ('collision','ik') for v in cfg[group].values()):
        raise ValueError('碰撞与 IK 阈值必须为有限正数')
    supplied = read(args.transforms) if args.transforms else None
    transforms, capture = resolve_frames(bags,names,supplied,DATA/'zero_pose_bags')
    if capture['transform_source'] == 'urdf_estimate':
        print('离线模拟：采集关节为用户确认零位，相机外参来自 URDF 估算')
    groups = read(args.groups) if args.groups else {key:key for key in names}
    for key in names:
        if not isinstance(groups.get(key), str) or not groups[key].strip():
            raise ValueError(f'{key} 缺少采集分组')
    yolo = read(share('yolo')/'config/inference.yaml')['realtime_inference']['ros__parameters']
    if args.confidence is not None:
        if not 0 < args.confidence <= 1:
            raise ValueError('分割置信度应大于 0 且不超过 1')
        yolo['confidence'] = args.confidence
    yolo['model'] = str(Path(yolo['model'] or ROOT/'src/yolo/models/energy_best.pt').expanduser().resolve())
    gripper = read(ASSET/'config.json')
    validate(gripper)
    gen = read(share('grasp_generation')/'config/node.yaml')['grasp_generation']['ros__parameters']
    gen = {key:gen[key] for key in ('samples','min_cloud_points')}
    if args.samples is not None:
        gen['samples'] = args.samples
    if gen['samples'] < 1:
        raise ValueError('候选数量必须为正')
    checkpoint = Path(os.environ['GRASPGENX_CHECKPOINT_DIR']).resolve()
    job = dict(ik_stages=['pre','grasp'],capture=capture,
               bags=str(bags), frames=names, groups=groups, transforms=transforms,
               workflow=cfg, generator=gen, gripper=gripper, yolo=yolo,
               gen_path=find_latest_checkpoint(str(checkpoint/'gen')),
               dis_path=find_latest_checkpoint(str(checkpoint/'dis')), results={})
    mesh = gripper_mesh(ASSET,gripper)
    samples = trimesh.sample.sample_surface(mesh,cfg['collision']['num_samples'],seed=cfg['seed'])[0]
    arm = Arm(share('motion_planning')/'config', gripper)
    folder.mkdir(exist_ok=False,parents=True)
    (folder/'clouds').mkdir()
    (folder/'auto').mkdir()
    np.savez_compressed(folder/'mesh.npz', vertices=mesh.vertices, faces=mesh.faces, samples=samples)
    save(folder/'task.json', job)
    subprocess.run([str(Path.home()/'.local/share/energy-lora/bin/python'),'-Bsu','-m',
                    'graspgenx_training.segment',str(folder)], check=True)
    import torch
    generator = Generator(gripper)
    for key in names:
        path = folder/'clouds'/f'{key}.npz'
        try:
            if not path.exists():
                raise ValueError(path.with_suffix('.error').read_text())
            with np.load(path) as file:
                points = file['xyz']
                stats = json.loads(str(file['stats']))
                stamp = int(file['stamp'])
                if 'stamp_ns' in capture and (stamp != capture['stamp_ns'][key]
                        or str(file['frame_id']) != 'camera_color_optical_frame'):
                    raise ValueError('补帧记录与相机消息不匹配')
            random.seed(cfg['seed'])
            np.random.seed(cfg['seed'])
            torch.manual_seed(cfg['seed'])
            poses, scores = generator.infer(points, gen['samples'])
            raw, scores = rank_candidates(poses, scores)
            result = screen(points,raw,gripper,job,samples,transforms[key],arm)
            np.savez_compressed(folder/'auto'/f'{key}.npz', **result, scores=scores)
            counts = dict(Counter(result['reason'].tolist()))
            job['results'][key] = dict(counts=counts,stats=stats,ik_enabled=True,stamp_ns=stamp)
            print(key, counts, '两点 IK', capture['transform_source'])
        except Exception as exc:
            job['results'][key] = {'error':str(exc)}
            print(key, '跳过', exc)
        save(folder/'task.json',job)
    if all('error' in record for record in job['results'].values()):
        raise RuntimeError('无有效帧，请检查 task.json')
    print('已保存', folder)


def main():
    parser = argparse.ArgumentParser(description='GraspGenX 离线判别器工作流')
    sub = parser.add_subparsers(dest='action', required=True)
    z = sub.add_parser('backfill-zero',help='仅对已确认六轴零位的单帧 Bag 创建补全副本')
    z.add_argument('--bags',type=Path,default=ROOT/'data/rosbags')
    z.add_argument('--output',type=Path,default=DATA/'zero_pose_bags')
    p = sub.add_parser('prepare',help='读取单帧 Bag、清洗、生成和自动筛选')
    p.add_argument('--bags',type=Path,default=ROOT/'data/rosbags')
    p.add_argument('--frames',nargs='+')
    p.add_argument('--config',type=Path,default=share('graspgenx_training')/'config/workflow.yaml')
    p.add_argument('--transforms',type=Path,help='每帧 T_base_camera 的 YAML')
    p.add_argument('--groups',type=Path,help='每帧所属采集组的 YAML')
    p.add_argument('--samples',type=int)
    p.add_argument('--confidence',type=float,help='仅本批次使用的 YOLO 置信度阈值')
    ui = sub.add_parser('auto',help='自动打标、进度和两点筛选结果回看')
    ui.add_argument('task',nargs='?',default=None,help='默认回看的两点任务名')
    ui.add_argument('--port',type=int,default=8084)
    ui.add_argument('--window',action='store_true',help='同时打开本机 Qt 自动打标窗口')
    r = sub.add_parser('review',help='打开本机 Viser 审核队列')
    r.add_argument('--port',type=int,default=8083)
    r.add_argument('--window',action='store_true',help='同时打开本机 Qt 审核窗口')
    t = sub.add_parser('train',help='用已审核标签微调判别器')
    t.add_argument('--epochs',type=int)
    t.add_argument('--check-only',action='store_true',help='仅检查并导出数据')
    for command in (p,r,t):
        command.add_argument('task',type=Path,help='任务名或绝对路径')
    sub.add_parser('test',help='运行 CPU 测试')
    args = parser.parse_args()
    if args.action == 'auto':
        from .auto import serve
        serve(args.task, args.port, args.window)
        return
    if args.action == 'backfill-zero':
        backfill(args.bags.resolve(),args.output.resolve(),share('rm_description'))
        return
    if args.action == 'test':
        suite = unittest.defaultTestLoader.discover(str(ROOT/'src/graspgenx_training/test'))
        raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
    folder = (DATA/args.task).resolve()
    if args.action == 'prepare':
        prepare(args, folder)
        return
    job = json.loads((folder/'task.json').read_text())
    if set(job['frames']) != set(job['results']):
        raise ValueError('任务仍在自动处理或中途退出，请检查 task.json')
    if args.action == 'review':
        from .review import serve
        serve(folder, job, args.port, args.window)
    else:
        from .train import train
        train(folder, job, args.epochs, args.check_only)


if __name__ == '__main__':
    main()
