"""Run in the same isolated Python as the online YOLO node."""
import json
import os
from pathlib import Path
import sqlite3
import sys

sys.path.append('/usr/lib/python3/dist-packages')
import numpy as np
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CameraInfo, Image
import yaml
from yolo.pointcloud import Calibration, project
from yolo.realtime_inference import extract


def read_frame(path):
    meta = yaml.safe_load((path/'metadata.yaml').read_text())['rosbag2_bagfile_information']
    if meta['storage_identifier'] != 'sqlite3' or len(meta['relative_file_paths']) != 1:
        raise ValueError('只支持 data_recorder 单帧 SQLite3 Bag')
    db = (path/meta['relative_file_paths'][0]).resolve()
    if db.parent != path.resolve():
        raise ValueError('Bag 文件路径异常')
    con = sqlite3.connect(db.as_uri()+'?mode=ro', uri=True)
    types = {'/camera/color/image_raw': Image, '/camera/depth/aligned': Image,
             '/camera/color/camera_info': CameraInfo}
    row = {}
    try:
        for name, buf in con.execute('SELECT t.name,m.data FROM messages m JOIN topics t ON t.id=m.topic_id'):
            if name in types:
                if name in row:
                    raise ValueError('同一个 Bag 内有多帧')
                row[name] = deserialize_message(buf, types[name])
    finally:
        con.close()
    b, z, c = [row[k] for k in types]
    h, w = c.height, c.width
    if (not c.header.frame_id or b.header != c.header or z.header != c.header
            or (b.encoding,z.encoding) != ('bgr8','32FC1') or z.is_bigendian
            or any((x.height, x.width) != (h,w) for x in (b,z))
            or (b.step,z.step) != (3*w,4*w) or c.distortion_model not in ('plumb_bob','rational_polynomial')):
        raise ValueError('RGB-D 时间戳、坐标系、内参或编码不一致')
    cal = Calibration(w,h,c.k[0],c.k[4],c.k[2],c.k[5],tuple(c.d))
    return (np.frombuffer(b.data,np.uint8).reshape(h,w,3),
            np.frombuffer(z.data,'<f4').reshape(h,w), cal.rays(), c.header)


def main(folder):
    os.environ.update(YOLO_CONFIG_DIR=str(Path(sys.prefix)/'ultralytics-config'),
                      YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    from ultralytics import YOLO
    job = json.loads((folder/'task.json').read_text())
    cfg = job['yolo']
    net = YOLO(cfg['model'], task='segment')
    for name in job['frames']:
        try:
            bgr, depth, rays, head = read_frame(Path(job['bags'])/name)
            result = net.predict(bgr, conf=cfg['confidence'], device=0, quantize=16,
                                 verbose=False, imgsz=cfg['imgsz'], retina_masks=True)[0]
            mask, _ = extract(result, depth.shape, False)
            stats = {}
            _, cloud = project(bgr, mask, depth, rays, cfg, report=stats)
            if len(cloud.xyz) < job['generator']['min_cloud_points']:
                raise ValueError(f'目标点数不足 {len(cloud.xyz)}')
            stamp = head.stamp.sec*10**9 + head.stamp.nanosec
            np.savez_compressed(folder/'clouds'/f'{name}.npz', xyz=cloud.xyz, rgb=cloud.rgb,
                                image=bgr[:,:,::-1], frame_id=head.frame_id, stamp=stamp,
                                stats=json.dumps(stats), mask=mask)
            print(name, '点云', stats['input_points'], '→', len(cloud.xyz))
        except Exception as exc:
            (folder/'clouds'/f'{name}.error').write_text(str(exc))
            print(name, '跳过', exc)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
