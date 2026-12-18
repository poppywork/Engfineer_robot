"""Offline tests. The mocks neither send commands nor publish transforms."""
import json
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from std_msgs.msg import Header
from std_srvs.srv import Trigger

from grasp_workcell.controller import Controller, run_plan
from grasp_workcell.records import Round
from grasp_workcell.view import gripper_meshes
from yolo.pointcloud import Calibration
from yolo.rgbd_topics import image, info


def response(number, target=True):
    h = Header(frame_id='camera_color_optical_frame')
    h.stamp.sec = number
    rgb = np.full((12, 16, 3), number, np.uint8)
    depth = np.full((12, 16), .5, np.float32)
    mask = np.zeros((12, 16), np.uint8)
    if target:
        mask[2:10, 1:14] = 255
    return SimpleNamespace(header=h, round_id=number, error='', model='test', confidence=.9,
                           color=image(h, rgb, 'bgr8'), depth=image(h, depth, '32FC1'),
                           mask=image(h, mask, 'mono8'), intrinsics=info(h, Calibration(16, 12, 100., 100., 8., 6.)))


def capture(i, target=True):
    record = Round(i, 'test', {})
    record.ingest(response(i, target), dict(erode_px=0, min_depth_m=.15, max_depth_m=6.,
                                            voxel_m=0., outlier_neighbors=0))
    return record


class RoundTests(unittest.TestCase):
    def test_reject_mixed_frames(self):
        record = Round(2, 'test', {})
        with self.assertRaises(ValueError):
            record.ingest(response(1), {})
        result = response(2)
        result.mask.header = Header(frame_id='camera_color_optical_frame')
        with self.assertRaises(ValueError):
            record.ingest(result, {})

    def test_busy(self):
        node = SimpleNamespace(stage='segment', command=Mock())
        for action in ('recognize', 'save', 'clear', 'plan', 'preview'):
            reply = Controller.callback(node, action)(None, Trigger.Response())
            self.assertFalse(reply.success)
        node.command.assert_not_called()

    def test_round_data_isolation(self):
        first = capture(1)
        first.kept = [np.eye(4)]
        first.scores = [.7]
        first.plan = dict(start=np.zeros(6))
        second = capture(2, False)
        with TemporaryDirectory() as root:
            a = Path(first.export(root))
            b = Path(second.export(root))
            self.assertNotEqual(a, b)
            self.assertTrue((a/'trajectory.json').exists())
            self.assertFalse((b/'trajectory.json').exists())
            self.assertIsNone(json.loads((b/'best_grasp.json').read_text()))
            self.assertEqual(json.loads((b/'filtered_grasps.json').read_text()), [])
            self.assertEqual(cv2.imread(str(a/'rgb.png'))[0, 0, 0], 1)
            self.assertEqual(cv2.imread(str(b/'rgb.png'))[0, 0, 0], 2)
            np.testing.assert_array_equal(np.load(b/'depth.npy'), second.depth)
            self.assertIn(b'element vertex 0', (b/'target_cloud.ply').read_bytes())
            self.assertIsNone(json.loads((b/'transforms.json').read_text())['base_from_camera'])

    def test_save_no_overwrite_or_partial_directory(self):
        r = capture(1)
        with TemporaryDirectory() as root:
            a = r.export(root)
            b = r.export(root)
            self.assertNotEqual(a, b)
            with patch('grasp_workcell.records.cv2.imwrite', return_value=False):
                with self.assertRaises(OSError):
                    r.export(root)
            self.assertEqual(len(list(Path(root).iterdir())), 2)

    def test_no_fallback_transform_for_planning(self):
        planner = Mock()
        r = capture(1)
        with self.assertRaises(ValueError):
            run_plan(planner, r, np.zeros(6), {})
        planner.plan.assert_not_called()

    def test_path_uses_contiguous_batches_and_selected_rank(self):
        r = capture(1)
        r.base = np.eye(4)
        r.kept = [np.eye(4), np.eye(4)]
        r.kept[1][0, 3] = .2
        r.selected = 1
        planner = Mock()
        rows = np.zeros((6, 35)).T
        planner.plan.return_value = (np.eye(4), rows[:11], rows[10:], rows, 25000000)

        def state(q):
            self.assertTrue(q.flags.c_contiguous)
            return q

        def fk(state):
            matrix = Mock()
            matrix.cpu.return_value.numpy.return_value = np.repeat(np.eye(4)[None], len(state), axis=0)
            tcp = Mock()
            tcp.get_matrix.return_value.reshape.return_value = matrix
            result = Mock()
            result.tool_poses.to_dict.return_value = {'tcp_link': tcp}
            return result

        planner.state.side_effect = state
        planner.p.compute_kinematics.side_effect = fk
        result = run_plan(planner, r, np.zeros(6), dict(max_candidates=10, retreat_m=.08))
        self.assertEqual(result['rank'], 2)
        self.assertEqual(result['goal'][0, 3], .2)
        self.assertEqual(len(result['tcp_xyz']), 35)

    def test_preview_uses_tcp_offset_once(self):
        cfg = dict(base_rotation=np.eye(4), fingertip=[0., 0., .117],
                   open=dict(joint_gripper_up=-.01))
        palm, a, b = gripper_meshes(np.eye(4), cfg)
        self.assertAlmostEqual(palm.pose.position.z, -.117)
        self.assertAlmostEqual(a.pose.position.x, -.01)
        self.assertAlmostEqual(b.pose.position.x, .01)
        self.assertAlmostEqual(a.pose.position.z, -.016)


if __name__ == '__main__':
    unittest.main()
