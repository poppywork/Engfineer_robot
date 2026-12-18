"""Run the existing prepare command off the viewer thread, isolated from review."""
from collections import Counter
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

import yaml

from .capture import resolve_frames


def bag_names(directory):
    return sorted(p.name for p in directory.glob('frame_*') if (p/'metadata.yaml').is_file())


def select_frames(names, first, last, subset):
    if not names or first not in names or last not in names:
        raise ValueError('请先扫描单帧 Bag 目录')
    if subset.strip():
        keys = re.split(r'[,，\s]+',subset.strip().strip(',，'))
        unknown = sorted(set(keys)-set(names))
        if unknown:
            raise ValueError('找不到帧 ' + ', '.join(unknown[:3]))
        return sorted(set(keys))
    i, j = names.index(first), names.index(last)
    if i > j:
        raise ValueError('起始帧应在结束帧之前')
    return names[i:j+1]


def task_path(root, name):
    if not re.fullmatch(r'[\w][\w.-]{0,79}',name):
        raise ValueError('任务名请使用中文、字母、数字、下划线或短横线，最长 80 字')
    path = root/name
    if path.exists() or path.is_symlink():
        raise ValueError('该任务名已存在，请换一个名字')
    return path


def read_job(folder):
    job = json.loads((folder/'task.json').read_text())
    if job.get('ik_stages') != ['pre','grasp']:
        raise ValueError('仅支持两点 IK 自动打标结果')
    return job


def totals(job):
    counts = Counter()
    for item in job['results'].values():
        counts.update(item.get('counts',{}))
    return counts


def list_tasks(root):
    tasks = []
    for p in sorted(root.glob('*/task.json'), key=lambda p:p.stat().st_mtime, reverse=True):
        try:
            if read_job(p.parent)['results']:
                tasks.append(p.parent.name)
        except (ValueError, KeyError, OSError):
            continue
    return tasks


def prepare_options(root, name, bags, keys, transforms, groups, samples, confidence):
    folder = task_path(root,name)
    options = [str(folder),'--bags',str(bags),'--frames',*keys,
               '--samples',str(samples),'--confidence',str(confidence)]
    supplied = None
    for flag, text in [('--transforms',transforms),('--groups',groups)]:
        if text.strip():
            path = Path(text.strip()).expanduser().resolve()
            if not path.is_file() or path.suffix.lower() not in ('.yaml','.yml','.json'):
                raise ValueError(f'请检查参数文件 {path.name}')
            mapping = yaml.safe_load(path.read_text())
            if not isinstance(mapping,dict) or not set(keys) <= mapping.keys():
                raise ValueError(f'{path.name} 未覆盖所选帧')
            if flag == '--transforms':
                supplied = mapping
            options.extend((flag,str(path)))
    resolve_frames(bags,keys,supplied,root/'zero_pose_bags')
    return folder,options


class Batch:
    """One local child process group. Progress is read from completed frame records."""
    def __init__(self, folder, options, config, count):
        self.folder, self.count = folder,count
        self.stop_at = None
        self.tmp = tempfile.TemporaryDirectory(prefix='graspgenx-auto-')
        path = Path(self.tmp.name)/'workflow.yaml'
        path.write_text(yaml.safe_dump(config))
        self.log = tempfile.TemporaryFile()
        try:
            self.proc = subprocess.Popen(
                [sys.executable,'-Bu','-m','graspgenx_training.cli','prepare',*options,
                 '--config',str(path)], stdout=self.log,stderr=subprocess.STDOUT,
                start_new_session=True, stdin=subprocess.DEVNULL)
        except Exception:
            self.close()
            raise

    def progress(self):
        clouds = self.folder/'clouds'
        segmented = len(list(clouds.glob('*.npz'))) + len(list(clouds.glob('*.error')))
        job = read_job(self.folder) if (self.folder/'task.json').exists() else None
        n = len(job['results']) if job else 0
        if segmented < self.count:
            stage = f'YOLO 分割与清洗　{segmented} / {self.count}'
        else:
            stage = f'生成、碰撞与两点 IK　{n} / {self.count}'
        return job, stage, min(100.,50.*(segmented+n)/self.count)

    def stop(self):
        if self.stop_at is None and self.proc.poll() is None:
            self.stop_at = time.monotonic()
            try:
                os.killpg(self.proc.pid,signal.SIGTERM)
            except ProcessLookupError:
                pass

    def error(self):
        self.log.seek(max(0,os.fstat(self.log.fileno()).st_size-4096))
        return self.log.read().decode(errors='replace').strip().split('\n')[-1][-260:]

    def close(self):
        if hasattr(self,'proc'):
            self.stop()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid,signal.SIGKILL)
                self.proc.wait()
        self.log.close()
        self.tmp.cleanup()
