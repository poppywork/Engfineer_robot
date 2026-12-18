"""Build cuRobo kinematics from the Engineer URDF and the saved Viser frame."""
from pathlib import Path
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from grasp_generation.generator import validate

NAMES = [f'joint_{i}' for i in range(1, 7)]
TCP = 'tcp_link'


def _collision_model(robot, kin, path):
    spheres = yaml.safe_load(path.read_text())['collision_spheres']
    links = [link.get('name') for link in robot.findall('link')
             if link.find('collision') is not None]
    if not links or set(links) != set(spheres):
        raise ValueError(f'{path} 与 URDF 的碰撞连杆不匹配，缺少 {sorted(set(links)-set(spheres))}，'
                         f'多出 {sorted(set(spheres)-set(links))}')
    ignore = {name: [] for name in links}
    extra = kin.get('self_collision_ignore')
    if extra is not None:
        if not isinstance(extra, dict):
            raise ValueError('self_collision_ignore 必须为连杆到连杆列表的映射')
        for parent, children in extra.items():
            if parent not in ignore:
                raise ValueError(f'self_collision_ignore 包含未知碰撞连杆 {parent}')
            for child in children or []:
                if child not in ignore:
                    raise ValueError(f'self_collision_ignore 包含未知碰撞连杆 {child}')
                if parent == child:
                    continue
                if child not in ignore[parent]:
                    ignore[parent].append(child)
                if parent not in ignore[child]:
                    ignore[child].append(parent)
    for name in links:
        if not spheres[name]:
            raise ValueError(f'{name} 缺少碰撞球')
        for ball in spheres[name]:
            center = np.asarray(ball['center'], dtype=float)
            radius = float(ball['radius'])
            if (center.shape != (3,) or not np.isfinite(center).all()
                    or not np.isfinite(radius) or radius <= 0):
                raise ValueError(f'{name} 碰撞球的中心或半径无效')
    # Ignore directly attached components, including the camera mount, plus
    # any additional pairs configured above.
    for joint in robot.findall('joint'):
        parent = joint.find('parent').get('link')
        child = joint.find('child').get('link')
        if parent in ignore and child in ignore:
            if child not in ignore[parent]:
                ignore[parent].append(child)
            if parent not in ignore[child]:
                ignore[child].append(parent)
    kin.update(collision_spheres=spheres, collision_link_names=links,
               self_collision_ignore=ignore, self_collision_buffer=dict.fromkeys(links, 0.0))


def robot_config(directory, temp, gripper, urdf_xml=None):
    validate(gripper)
    config = yaml.safe_load((directory/'engineer_robot.yaml').read_text())
    kin = config['robot_cfg']['kinematics']
    description = Path(get_package_share_directory('rm_description'))
    robot = ET.ElementTree(ET.fromstring(urdf_xml)) if urdf_xml else ET.parse(description/kin['urdf_path'])
    _collision_model(robot, kin, description/kin['collision_spheres'])
    # Only the temporary cuRobo model needs to be free of mesh dependencies.
    for link in robot.findall('link'):
        for elem in link.findall('visual') + link.findall('collision'):
            link.remove(elem)
    # Wizard base_rotation maps original link_6 coordinates into the canonical frame.
    canonical = np.asarray(gripper['base_rotation'], dtype=float)
    mount = np.linalg.inv(canonical)
    fingertip = np.asarray(gripper['fingertip'], dtype=float)
    mount[:3, 3] += mount[:3, :3] @ fingertip
    root = robot.getroot()
    ET.SubElement(root, 'link', name=TCP)
    tcp = ET.SubElement(root, 'joint', name='tcp_fixed', type='fixed')
    ET.SubElement(tcp, 'parent', link='link_6')
    ET.SubElement(tcp, 'child', link=TCP)
    origin = ET.SubElement(tcp, 'origin')
    origin.set('xyz', ' '.join(map(str, mount[:3, 3])))
    origin.set('rpy', ' '.join(map(str, Rotation.from_matrix(mount[:3, :3]).as_euler('xyz'))))
    q = float(gripper['open']['joint_gripper_up'])
    for finger, pos in [('up', q), ('down', -q)]:
        joint = robot.find(f"./joint[@name='joint_gripper_{finger}']")
        origin = joint.find('origin')
        xyz = np.fromstring(origin.get('xyz'), sep=' ')
        rotation = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy'), sep=' '))
        axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
        origin.set('xyz', ' '.join(map(str, xyz + rotation.apply(axis * pos))))
        joint.set('type', 'fixed')
        for elem in list(joint):
            if elem.tag in ('limit', 'axis', 'mimic'):
                joint.remove(elem)
    urdf = Path(temp)/'engineer.urdf'
    robot.write(urdf, encoding='utf-8', xml_declaration=True)
    kin['urdf_path'] = str(urdf)
    kin['asset_root_path'] = str(directory)
    return config
