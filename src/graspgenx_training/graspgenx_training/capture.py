"""Reconstruct camera TF only for a user-confirmed zero-joint capture set."""
import hashlib
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from .screen import origin, rigid


def zero_chain(description):
    source = description/'urdf/engineer_camera.urdf'
    spec = yaml.safe_load((description/'config/handeye_urdf.yaml').read_text())
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if (digest != spec['urdf_sha256'] or spec['parent_frame'] != 'link_4'
            or spec['child_frame'] != 'camera_color_optical_frame'
            or spec['translation_unit'] != 'm' or spec['source'] != 'urdf_estimate'):
        raise ValueError('手眼初值与当前 URDF 不匹配，请重新核对')
    tree = ET.parse(source)
    edges = []
    frames = {'base_link':np.eye(4)}
    names = [f'joint_{i}' for i in range(1,7)]
    for name in names + spec['fixed_joints']:
        joint = tree.find(f"./joint[@name='{name}']")
        fixed = name not in names
        if joint.get('type') != ('fixed' if fixed else 'revolute'):
            raise ValueError('关节类型与零位模型不匹配')
        parent = joint.find('parent').get('link')
        child = joint.find('child').get('link')
        pose = origin(joint.find('origin'))  # Revolute joint at q=0.
        frames[child] = frames[parent] @ pose
        edges.append((fixed,parent,child,pose))
    base = frames['link_4'] @ rigid(spec['T_link4_camera'])
    if not np.allclose(base, frames[spec['child_frame']], atol=1e-10):
        raise ValueError('手眼矩阵与相机固定关节不一致')
    return names, edges, base, digest


def read_messages(path):
    meta = yaml.safe_load((path/'metadata.yaml').read_text())['rosbag2_bagfile_information']
    files = meta['relative_file_paths']
    if len(files) != 1 or meta['storage_identifier'] != 'sqlite3':
        raise ValueError(f'{path} 不是单文件 SQLite3 Bag')
    db = (path/files[0]).resolve()
    if db.parent != path.resolve():
        raise ValueError('无效的 Bag 文件路径')
    con = sqlite3.connect(db.as_uri()+'?mode=ro',uri=True)
    try:
        return con.execute('SELECT t.name,t.type,m.data,m.timestamp FROM messages m '
                           'JOIN topics t ON t.id=m.topic_id ORDER BY m.id').fetchall()
    finally:
        con.close()


def augment_frame(src, dst, names, edges):
    import rosbag2_py as bag
    from rclpy.serialization import deserialize_message, serialize_message
    from sensor_msgs.msg import Image, CameraInfo, JointState
    from geometry_msgs.msg import TransformStamped
    from tf2_msgs.msg import TFMessage

    rows = read_messages(src)
    expected = {'/camera/color/image_raw':Image, '/camera/depth/aligned':Image,
                '/camera/color/camera_info':CameraInfo}
    if len(rows) != 3 or set(r[0] for r in rows) != set(expected):
        raise ValueError(f'{src} 只接受缺少关节与 TF 的单帧 RGB-D Bag')
    stamps = set()
    for name, kind, buf, stamp in rows:
        header = deserialize_message(buf,expected[name]).header
        if header.frame_id != 'camera_color_optical_frame':
            raise ValueError(f'{src} 相机坐标系不匹配')
        stamps.update((stamp,header.stamp.sec*10**9+header.stamp.nanosec))
    if len(stamps) != 1:
        raise ValueError(f'{src} 原始消息时间戳不一致')
    joints = JointState(name=names, position=[0.]*len(names))
    joints.header.stamp = header.stamp
    dynamic, static = TFMessage(), TFMessage()
    for fixed,parent,child,pose in edges:
        t = TransformStamped(child_frame_id=child)
        t.header.stamp = header.stamp
        t.header.frame_id = parent
        xyz, q = t.transform.translation,t.transform.rotation
        xyz.x,xyz.y,xyz.z = pose[:3,3].tolist()
        q.x,q.y,q.z,q.w = Rotation.from_matrix(pose[:3,:3]).as_quat().tolist()
        (static if fixed else dynamic).transforms.append(t)
    extra = [('/joint_states','sensor_msgs/msg/JointState',joints),
             ('/tf','tf2_msgs/msg/TFMessage',dynamic),('/tf_static','tf2_msgs/msg/TFMessage',static)]
    writer = bag.SequentialWriter()
    writer.open(bag.StorageOptions(uri=str(dst),storage_id='sqlite3'),bag.ConverterOptions('cdr','cdr'))
    try:
        for name, kind, buf, ts in rows + [(n,k,serialize_message(m),stamp) for n,k,m in extra]:
            qos = ('- history: 1\n  depth: 1\n  reliability: 1\n  durability: 1\n'
                   '  deadline: {sec: 2147483647, nsec: 4294967295}\n'
                   '  lifespan: {sec: 2147483647, nsec: 4294967295}\n'
                   '  liveliness: 1\n  liveliness_lease_duration: {sec: 2147483647, nsec: 4294967295}\n'
                   '  avoid_ros_namespace_conventions: false\n') if name == '/tf_static' else ''
            writer.create_topic(bag.TopicMetadata(name=name,type=kind,serialization_format='cdr',
                                                 offered_qos_profiles=qos))
            writer.write(name,buf,ts)
    finally:
        writer.close()
    check = read_messages(dst)
    if check[:3] != rows or len(check) != 6:
        raise RuntimeError(f'{src} 补帧后数据校验失败')
    return stamp


def backfill(bags, output, description):
    names, edges, base, digest = zero_chain(description)
    frames = sorted(p for p in bags.glob('frame_*') if (p/'metadata.yaml').is_file())
    if not frames or output.exists():
        raise ValueError('需要有效的单帧 Bag 目录和未使用的输出目录')
    output.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        batch = Path(temp)/'bags'
        batch.mkdir()
        stamps = {f.name:augment_frame(f,batch/f.name,names,edges) for f in frames}
        manifest = dict(source_bags=str(bags.resolve()), joint_source='user_confirmed_zero',
                        joint_names=names, positions_rad=[0.]*len(names), stamp_ns=stamps,
                        transform_source='urdf_estimate', calibrated=False,
                        urdf_sha256=digest, T_base_camera=base.tolist())
        (batch/'capture.json').write_text(json.dumps(manifest,indent=2)+'\n')
        (batch/'transforms.yaml').write_text(yaml.safe_dump({k:base.tolist() for k in stamps}))
        batch.rename(output)
    print('已补齐',len(stamps),'帧，关节为用户确认零位，TF 为 URDF 估算',output)
    print(base)


def resolve_frames(bags, names, supplied, paired):
    """Use only this batch's timestamp-matched records, never assume future captures are zero."""
    if supplied is not None:
        if not isinstance(supplied,dict) or not set(names) <= supplied.keys():
            raise ValueError('--transforms 需要所有选中帧的 T_base_camera')
        transforms = {key:rigid(supplied[key]).tolist() for key in names}
    else:
        transforms = {}
    local = bags/'capture.json'
    manifest = local if local.is_file() else paired/'capture.json'
    if manifest.is_file():
        meta = json.loads(manifest.read_text())
        if local.is_file() or bags.resolve() == Path(meta['source_bags']):
            if supplied is None or all(np.allclose(t,meta['T_base_camera']) for t in transforms.values()):
                for key in names:
                    info = yaml.safe_load((bags/key/'metadata.yaml').read_text())['rosbag2_bagfile_information']
                    stamp = info['starting_time']['nanoseconds_since_epoch']
                    if stamp != meta['stamp_ns'].get(key):
                        raise ValueError(f'{key} 无匹配的零位采集记录，请提供 --transforms')
                    transforms[key] = rigid(meta['T_base_camera']).tolist()
                meta['stamp_ns'] = {k:meta['stamp_ns'][k] for k in names}
                return transforms,meta
    if not transforms:
        raise ValueError('缺少采集姿态，请提供 --transforms 或为已确认的零位 Bag 补帧')
    return transforms,dict(transform_source='provided')
