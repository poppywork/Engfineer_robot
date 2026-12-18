from tempfile import TemporaryDirectory
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import unittest
import yaml
from ament_index_python.packages import get_package_share_directory
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState

from motion_planning.node import read_joints
from motion_planning.planner import check_path, pregrasp, Rejected, retime
from motion_planning.robot import NAMES, _collision_model, robot_config


class PipelineTests(unittest.TestCase):
    def test_rotation_and_rejection(self):
        goal = np.eye(4)
        goal[:3, :3] = Rotation.from_euler('y', np.pi/2).as_matrix()
        pre = pregrasp(goal, .08)
        np.testing.assert_allclose(pre[:3, 3], [-.08, 0, 0], atol=1e-8)
        path = np.linspace(pre, goal, 10)
        check_path(path, goal, .08)
        for axis in (0, 1):
            bad = path.copy()
            bad[4, axis, 3] -= .02
            with self.assertRaises(Rejected):
                check_path(bad, goal, .08)


    def test_limits_and_feedback(self):
        q = np.arange(6, dtype=float)
        np.testing.assert_array_equal(read_joints(JointState(name=NAMES[::-1], position=q[::-1].tolist())), q)
        with self.assertRaises(ValueError):
            read_joints(JointState(name=NAMES[:-1], position=q[:-1].tolist()))
        assert retime(np.array([[0.], [.1], [0.]]), .01, 3., 5.) >= 200000000


    def test_tcp_and_fingers(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        tmp_path = Path(temp.name)
        rot = np.eye(4)
        rot[:3, :3] = Rotation.from_euler('x', .4).as_matrix()
        tip = [.01, 0, .13]
        cfg = dict(base_rotation=rot, fingertip=tip, open=dict(joint_gripper_up=-.01),
                   close=dict(joint_gripper_up=-.03), sweep_volume=dict(
                       extents=[.08, .02, .03], offset=tip, extents2=[.05, .02, .03], offset2=tip))
        model = robot_config(Path(__file__).resolve().parents[1]/'config', tmp_path, cfg)
        kin = model['robot_cfg']['kinematics']
        root = ET.parse(kin['urdf_path'])

        def xyz(name):
            return np.fromstring(root.find(f"./joint[@name='{name}']/origin").get('xyz'), sep=' ')

        np.testing.assert_allclose(xyz('tcp_fixed'), rot[:3, :3].T @ tip)
        np.testing.assert_allclose(xyz('joint_gripper_up'), [-.01, 0., .101], atol=1e-9)
        np.testing.assert_allclose(xyz('joint_gripper_down'), [.01, 0., .101], atol=1e-9)
        self.assertEqual([j.get('name') for j in root.findall('joint')
                          if j.get('type') != 'fixed'], NAMES)
        assert 'link_6' not in kin['self_collision_ignore']['link_4']
        self.assertIn('link_2', kin['self_collision_ignore']['link_4'])
        self.assertIn('link_4', kin['self_collision_ignore']['link_2'])
        assert all(kin['collision_spheres'][link] for link in kin['collision_link_names'])
        description = Path(get_package_share_directory('rm_description'))
        path = description/'config/engineer_camera_96.yml'
        self.assertEqual(kin['collision_spheres'], yaml.safe_load(path.read_text())['collision_spheres'])
        self.assertEqual(len(kin['collision_spheres']['camera_link']), 3)
        self.assertEqual(kin['self_collision_ignore']['camera_link'], ['link_4'])
        self.assertIn('camera_link', kin['self_collision_ignore']['link_4'])
        self.assertFalse({'link_store_left', 'link_store_right'} & set(kin['collision_link_names']))
        np.testing.assert_allclose(xyz('joint_camera_mount'), [.05, 0., .047])

    def test_reject_incomplete_spheres(self):
        description = Path(get_package_share_directory('rm_description'))
        robot = ET.parse(description/'urdf/engineer_camera.urdf')
        spheres = yaml.safe_load((description/'config/engineer_camera_96.yml').read_text())
        with TemporaryDirectory() as temp:
            path = Path(temp)/'invalid.yml'
            camera = spheres['collision_spheres'].pop('camera_link')
            path.write_text(yaml.safe_dump(spheres))
            with self.assertRaisesRegex(ValueError, 'camera_link'):
                _collision_model(robot, {}, path)
            camera[0]['radius'] = -1
            spheres['collision_spheres']['camera_link'] = camera
            path.write_text(yaml.safe_dump(spheres))
            with self.assertRaisesRegex(ValueError, 'camera_link'):
                _collision_model(robot, {}, path)


if __name__ == '__main__':
    unittest.main()
