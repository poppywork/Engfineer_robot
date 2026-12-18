import numpy as np
import unittest
from scipy.spatial.transform import Rotation
from grasp_generation.generator import process, validate
from grasp_generation.frames import matrix, pose_msg


class PipelineTests(unittest.TestCase):
    def test_filter(self):
        cfg = dict(sweep_volume=dict(offset=[0, 0, .1], extents=[.06, .04, .02]),
                   symmetric=True, fingertip=[0, 0, .1])
        poses = np.repeat(np.eye(4)[None], 5, axis=0)
        poses[0, :3, :3] = Rotation.from_euler('x', -np.pi/2).as_matrix()
        poses[1, 0, 3] = .02
        poses[2, 0, 3] = .5
        poses[3, 0, 0] = -1
        scores = np.array([.7, .9, .8, .6, np.nan])
        points = np.repeat([[0, .1, 0], [0, 0, .1]], 5, axis=0)
        raw, kept, scores = process(points, poses, scores, cfg, np.eye(3))
        assert len(raw) == 3 and scores == [.9, .7]
        assert raw[2][2, 1] < 0 < kept[1][2, 1]
        np.testing.assert_allclose(kept[1][:3, 3], [0, .1, 0], atol=1e-8)
        assert not process(points[:4], poses[:1], np.array([.7]), cfg)[1]


    def test_pose_roundtrip(self):
        t = np.eye(4)
        t[:3, :3] = Rotation.from_euler('xyz', [.4, -.2, 1.]).as_matrix()
        t[:3, 3] = [.3, .4, .5]
        msg = pose_msg(t)
        np.testing.assert_allclose(matrix(msg.position, msg.orientation), t, atol=1e-8)


    def test_invalid_box(self):
        with self.assertRaises(ValueError):
            validate(dict(sweep_volume=dict(extents=[0, .04, .02])))


if __name__ == '__main__':
    unittest.main()
