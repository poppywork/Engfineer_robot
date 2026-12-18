"""Only display coordinates are offset when there is no hand-eye calibration."""
from itertools import product

import numpy as np
from geometry_msgs.msg import Point, TransformStamped
from rclpy.qos import QoSProfile, DurabilityPolicy
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image, PointCloud2, JointState
from std_msgs.msg import ColorRGBA, Header
from tf2_ros import StaticTransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from grasp_generation.frames import pose_msg
from motion_planning.robot import NAMES
from yolo.rgbd_topics import cloud_message, image

NS = '/grasp_control/'
BASE = 'base_link'
GOLD = (1., .66, .12, 1.)
MINT = (.15, .96, .74, 1.)
BLUE = (.25, .68, 1., .8)


def point(p):
    return Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))


def rgba(values):
    return ColorRGBA(r=values[0], g=values[1], b=values[2], a=values[3])


def marker(kind, color, size, xyz=(0., 0., 0.)):
    m = Marker(header=Header(frame_id=BASE), type=kind, action=Marker.ADD)
    m.pose.orientation.w = 1.
    m.pose.position = point(xyz)
    m.color = rgba(color)
    m.scale.x = m.scale.y = m.scale.z = size
    return m


def lines(vertices, color, width=.002, strip=False):
    m = marker(Marker.LINE_STRIP if strip else Marker.LINE_LIST, color, width)
    m.points = [point(p) for p in vertices]
    return m


def arrow(goal, color, thick=.004, length=.07):
    m = marker(Marker.ARROW, color, thick)
    tip = goal[:3, 3]
    m.points = [point(tip-length*goal[:3, 2]), point(tip)]
    m.scale.y, m.scale.z = thick*2.4, thick*3.0
    return m


def offset(v):
    t = np.eye(4)
    t[:3, 3] = v
    return t


def gripper_meshes(goal, config):
    # Goal is TCP, Viser rotation maps link_6 geometry to the canonical frame.
    palm = goal @ offset(-np.array(config['fingertip'])) @ np.array(config['base_rotation'])
    q = config['open']['joint_gripper_up']
    for name, shift in [('link_6', None), ('link_gripper_up', q), ('link_gripper_down', -q)]:
        t = palm.copy()
        if shift is not None:
            j = offset([shift, 0., .101])
            j[:3, :3] = Rotation.from_euler('xyz', [np.pi, np.pi/2, 0.]).as_matrix()
            t = palm @ j
        m = marker(Marker.MESH_RESOURCE, (1., .67, .17, .56), 1.)
        m.mesh_resource = 'package://rm_description/meshes/'+name+'.STL'
        m.pose = pose_msg(t)
        yield m


class View:
    def __init__(self, node):
        self.node = node
        latch = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.layers = {name: node.create_publisher(MarkerArray, NS+'view/'+name, latch)
                       for name in ['cloud', 'grasps', 'tool', 'path', 'reference']}
        self.overlay = node.create_publisher(Image, NS+'overlay', latch)
        self.cloud = node.create_publisher(PointCloud2, NS+'target_cloud', latch)
        self.arm = node.create_publisher(JointState, NS+'display_joints', 1)
        self.static = StaticTransformBroadcaster(node)
        anchor = TransformStamped(header=Header(frame_id=BASE, stamp=node.get_clock().now().to_msg()),
                                  child_frame_id='gc_model/base_link')
        anchor.transform.rotation.w = 1.
        self.static.sendTransform(anchor)
        self.clear()

    def show(self, layer, objects):
        batch = [Marker(header=Header(frame_id=BASE), action=Marker.DELETEALL)]
        for i, m in enumerate(objects, 1):
            m.ns, m.id = layer, i
            batch.append(m)
        self.layers[layer].publish(MarkerArray(markers=batch))

    def clear(self):
        self.focus = [.12, -.15, .32]
        for layer in self.layers:
            self.show(layer, [])
        self.overlay.publish(Image())
        self.cloud.publish(PointCloud2())

    def snapshot(self, record):
        self.overlay.publish(image(record.header, record.overlay, 'bgr8'))
        self.cloud.publish(cloud_message(record.header, record.cloud))
        if not len(record.cloud.xyz):
            return
        center = np.median(record.cloud.xyz, axis=0)
        if record.base is None:
            # A separate view bay. This matrix never enters TF, planning, or export.
            self.display = np.eye(4)
            self.display[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
            self.display[:3, 3] = np.array([.12, -.54, .32])-self.display[:3, :3]@center
        else:
            self.display = record.base
        self.focus = (self.display[:3, :3]@center + self.display[:3, 3]).tolist()
        cloud = marker(Marker.POINTS, (1., 1., 1., 1.), .0026)
        cloud.pose = pose_msg(self.display)
        cloud.points = [point(p) for p in record.cloud.xyz]
        cloud.colors = [rgba((*rgb, 1.)) for rgb in (record.cloud.rgb/255.).tolist()]
        self.show('cloud', [cloud])
        tag = marker(Marker.TEXT_VIEW_FACING, MINT, .018, np.array(self.focus)+[0., 0., .17])
        tag.text = 'CAMERA  /  UNREGISTERED' if record.base is None else 'BASE  /  TCP'
        self.show('reference', [tag])

    def select(self, record):
        if not record.kept:
            return
        goal = self.display @ record.kept[record.selected]
        arrows = [arrow(self.display @ p, BLUE, .002, .052)
                  for i, p in enumerate(record.kept[:10]) if i != record.selected]
        arrows.extend([arrow(goal, GOLD, .005, .08), marker(Marker.SPHERE, MINT, .012, goal[:3, 3])])
        half = np.array(record.gripper['sweep_volume']['extents'])*.5
        corners = np.array(list(product([-1, 1], repeat=3)))*half
        world = corners@goal[:3, :3].T + goal[:3, 3]
        edges = [world[k] for i in range(8) for bit in (1, 2, 4) if not i & bit
                 for k in (i, i | bit)]
        arrows.append(lines(edges, MINT, .001))
        self.show('grasps', arrows)
        self.show('tool', gripper_meshes(goal, record.gripper))

    def path(self, plan):
        xyz = np.array(plan['tcp_xyz'])
        seam = len(plan['approach'])-1
        self.show('path', [lines(xyz[:seam+1], BLUE, .004, True),
                           lines(xyz[seam:], MINT, .005, True),
                           marker(Marker.SPHERE, GOLD, .018, plan['pregrasp'][:3, 3]),
                           arrow(plan['goal'], MINT, .003, .035)])

    def joints(self, q, opening):
        msg = JointState(name=NAMES+['joint_gripper_up'], position=[*map(float, q), float(opening)])
        msg.header.stamp = self.node.get_clock().now().to_msg()
        self.arm.publish(msg)
