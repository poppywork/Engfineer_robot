"""Generate a standalone six-axis robot, preserving all fixed parts, from the source macros."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
import yaml
from scipy.cluster.vq import kmeans2
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT/'motion_planning/config'
DESC = ROOT/'description'


def cover(path, count):
    # Uniform surface samples + original vertices, clustered in each link's own frame.
    mesh = trimesh.load_mesh(path, process=False)
    samples = mesh.sample(24000)
    # Wrist hinge cheeks surround joint 5. Fit the round ends along the hinge
    # axis and cap the flange from the inside to keep their narrow axial gap.
    extra = []
    vertices = mesh.vertices
    if path.stem == 'link_4':
        for y in [-.0345, .0345]:
            extra.append(dict(center=[0., y, .1215], radius=.0254))
        def rest(v):
            return v[(v[:,2] < .1215) & (np.hypot(v[:,0],v[:,2]-.1215) > .025)]
        samples, vertices = rest(samples), rest(vertices)
    if path.stem == 'link_6':
        extra.append(dict(center=[0., 0., .017], radius=.020))
        for radius, z, r, n in [(.010,.012,.015,8), (.019,.012,.015,12), (.024,.014,.0145,16), (.031,.014,.0145,24)]:
            for angle in np.arange(n)*2*np.pi/n:
                extra.append(dict(center=[round(float(radius*np.cos(angle)),7),
                                          round(float(radius*np.sin(angle)),7),z], radius=r+.0014))
        samples, vertices = samples[samples[:,2]>.017], vertices[vertices[:,2]>.017]
    centers, _ = kmeans2(samples, count, iter=18, minit='++', seed=42)
    distance, index = cKDTree(centers).query(np.vstack((vertices, samples)))
    radius = np.zeros(len(centers))
    np.maximum.at(radius, index, distance)
    radius += .001
    # In the folded pose, link_2 and link_4 have about 10 mm of clearance.
    # Fit spheres inside the two parallel supporting planes. Fill uncovered
    # surface patches with smaller spheres tangent to those planes.
    plane = {'link_2': (2, 1, .0195), 'link_4': (1, -1, .041)}.get(path.stem)
    if plane:
        from scipy.spatial.distance import cdist
        axis, sign, limit = plane
        radius = np.minimum(radius, limit-sign*centers[:,axis])
        if path.stem == 'link_4':
            radius = np.minimum(radius, limit-abs(centers[:,axis]))
        points = np.vstack((vertices, samples))
        gap = (cdist(points, centers)-radius).min(axis=1)
        while gap.max() > -.0004:
            if len(centers) > 500:
                raise RuntimeError(f'Unexpected mesh, check fit planes for {path}')
            c = points[gap.argmax()].copy()
            r = .015
            if path.stem == 'link_4':
                sign = np.sign(c[axis]) or 1
                if c[2] > .072:
                    # Thin cheeks near the hinge, staying inside their curved rim.
                    r = .007
                    c[0] -= np.clip(c[0], -.005, .005)
            c[axis] = sign*min(sign*c[axis], limit-r)
            centers = np.vstack([centers, c])
            radius = np.append(radius, r)
            gap = np.minimum(gap, np.linalg.norm(points-c, axis=1)-r)
    return extra + [dict(center=c.round(7).tolist(), radius=round(float(r), 7))
                    for c, r in zip(centers, radius)]


def main():
    np.random.seed(42)
    root = ET.Element('robot', name='engineer')
    for name in ['arm', 'gripper']:
        root.extend(list(ET.parse(DESC/f'urdf/{name}.xacro').getroot()[0]))
    joints = [f'joint_{i}' for i in range(1, 7)]
    ignore, spheres = {}, {}
    for link in root.findall('link'):
        name = link.get('name')
        path = DESC/'meshes'/f'{name}.STL'
        assert link.find('collision/origin').get('xyz') == '0 0 0'
        count = {'base_link': 60, 'link_1': 22, 'link_2': 28, 'link_3': 26,
                 'link_4': 32, 'link_5': 10, 'link_6': 45}.get(name, 15)
        spheres[name] = cover(path, count)
        ignore[name] = []
        # Kinematics and sphere model only. The complete visual URDF stays in description.
        for tag in ('visual', 'collision'):
            link.remove(link.find(tag))
    for j in root.findall('joint'):
        a, b = j.find('parent').get('link'), j.find('child').get('link')
        ignore[a].append(b)
        ignore[b].append(a)
        if j.get('type') == 'prismatic':
            j.set('type','fixed')
            for child in list(j):
                if child.tag in ('limit','axis','mimic'):
                    j.remove(child)
    ET.SubElement(root, 'link', name='tcp_link')
    joint = ET.SubElement(root, 'joint', name='tcp_fixed', type='fixed')
    ET.SubElement(joint,'parent',link='link_6')
    ET.SubElement(joint,'child',link='tcp_link')
    ET.SubElement(joint,'origin',xyz='0 0 0',rpy='0 0 0')
    ET.indent(root)
    ET.ElementTree(root).write(CONFIG/'engineer.urdf', encoding='utf-8', xml_declaration=True)
    kin = dict(format_version=2.0, use_global_cumul=True, base_link='base_link',
               urdf_path='engineer.urdf', collision_link_names=list(spheres),
               collision_spheres='collision_spheres.yaml', collision_sphere_buffer=0.,
               tool_frames=['tcp_link'], self_collision_ignore=ignore,
               self_collision_buffer=dict.fromkeys(spheres, 0.),
               cspace=dict(joint_names=joints, cspace_distance_weight=[1.]*6,
                           null_space_weight=[1.]*6, max_acceleration=6., max_jerk=500.,
                           default_joint_position=[0., .8, -1.2, 0., .4, 0.]))
    (CONFIG/'engineer_robot.yaml').write_text(yaml.safe_dump({'robot_cfg': {'kinematics':kin}},sort_keys=False))
    (CONFIG/'collision_spheres.yaml').write_text(yaml.safe_dump({'collision_spheres':spheres},sort_keys=False))
    print('Spheres:', sum(map(len,spheres.values())))


if __name__ == '__main__':
    main()
