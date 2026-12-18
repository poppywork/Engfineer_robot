"""One snapshot owns all data through inference, planning and atomic export."""
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import json
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from yolo.pointcloud import Calibration, project


@dataclass
class Round:
    number: int
    source: str
    gripper: dict
    created: str = field(default_factory=lambda: datetime.now().astimezone().isoformat(timespec='microseconds'))
    header: object = None
    cloud: object = None
    base: object = None
    capture_joints: object = None
    raw: list = field(default_factory=list)
    raw_scores: list = field(default_factory=list)
    kept: list = field(default_factory=list)
    scores: list = field(default_factory=list)
    selected: int = 0
    plan: dict = None
    times: dict = field(default_factory=dict)
    outcome: str = ''
    planning: str = ''
    saved: str = ''

    def ingest(self, res, cfg):
        if res.round_id != self.number:
            raise ValueError('轮次号不匹配')
        if res.error:
            raise RuntimeError(res.error)
        c = res.intrinsics
        if not c.header.frame_id or any(m.header != c.header for m in (res.color, res.mask, res.depth)):
            raise ValueError('彩色、深度、掩码或相机内参不属于同一帧')
        self.header = c.header
        self.model, self.confidence = res.model, float(res.confidence)
        self.cal = Calibration(c.width, c.height, c.k[0], c.k[4], c.k[2], c.k[5], tuple(c.d))

        def pixels(m, encoding, dtype, channels=1):
            if (m.height, m.width, m.encoding) != (c.height, c.width, encoding):
                raise ValueError('分辨率或图像编码错误')
            shape = (c.height, c.width) if channels == 1 else (c.height, c.width, channels)
            return np.frombuffer(m.data, dtype).reshape(shape)

        self.rgb = pixels(res.color, 'bgr8', np.uint8, 3)
        self.depth = pixels(res.depth, '32FC1', np.float32)
        self.mask = pixels(res.mask, 'mono8', np.uint8)
        self.overlay = self.rgb.copy()
        use = self.mask > 0
        self.overlay[use] = .53*self.rgb[use] + .47*np.array([165, 236, 39])
        contours, _ = cv2.findContours(self.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(self.overlay, contours, -1, (154, 250, 47), 1)
        self.masked, self.cloud = project(self.rgb, self.mask, self.depth, self.cal.rays(), cfg)

    def export(self, root):
        if self.cloud is None:
            raise ValueError('本轮没有可保存的图像')
        stamp = self.header.stamp
        root = Path(root)
        root.mkdir(exist_ok=True, parents=True)
        name = datetime.fromisoformat(self.created).strftime('%Y%m%d_%H%M%S') + f'_round_{self.number:03d}'
        with TemporaryDirectory(dir=root, prefix='.saving-') as temp:
            folder = Path(temp)

            def write(stem, obj):
                text = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False,
                                  default=lambda a: a.tolist())
                (folder/(stem+'.json')).write_text(text+'\n', encoding='utf8')

            for stem, data in [('rgb', self.rgb), ('mask', self.mask), ('segmentation', self.overlay)]:
                if not cv2.imwrite(str(folder/(stem+'.png')), data):
                    raise OSError(f'写入 {stem}.png 失败')
            np.save(folder/'depth.npy', self.depth)
            np.save(folder/'masked_depth.npy', self.masked)
            self.cloud.save(folder/'target_cloud.ply')
            write('camera_info', vars(self.cal))
            write('gripper_config', self.gripper)
            write('transforms', dict(base_from_camera=self.base, frame=self.header.frame_id))
            write('joint_states', dict(capture=self.capture_joints,
                planning_start=self.plan['start'] if self.plan else None))
            raw = [dict(matrix=p, score=s) for p, s in zip(self.raw, self.raw_scores)]
            kept = [dict(rank=i+1, matrix=p, score=s) for i, (p, s) in enumerate(zip(self.kept, self.scores))]
            write('raw_grasps', raw)
            write('filtered_grasps', kept)
            write('best_grasp', kept[0] if kept else None)
            if self.plan:
                write('trajectory', self.plan)
            write('metadata', dict(round_id=self.number, created=self.created, source=self.source,
                 stamp_ns=stamp.sec*10**9+stamp.nanosec, frame=self.header.frame_id,
                 model=self.model, confidence=self.confidence, points=len(self.cloud.xyz),
                 samples=len(raw), kept=len(kept), selected_rank=self.selected+1 if kept else None,
                 outcome=self.outcome, planning=self.planning, durations_ms=self.times,
                 units='m, rad', raw_origin='canonical gripper', filtered_origin='TCP',
                 registered=self.base is not None, planned=self.plan is not None))
            revision = 1
            dest = root/name
            while dest.exists():
                revision += 1
                dest = root/(name+f'_v{revision:02d}')
            folder.rename(dest)
        return str(dest)
