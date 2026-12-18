import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from std_msgs.msg import Header

from yolo.orbbec_camera import Frame
from yolo.pointcloud import Calibration, project
from yolo.rgbd_topics import cloud_message, image, info


class ProjectionTest(unittest.TestCase):
    def setUp(self):
        self.bgr = np.full((3, 4, 3), [1, 2, 3], np.uint8)
        self.mask = np.full((3, 4), 255, np.uint8)
        self.cal = Calibration(4, 3, 2., 4., 1., 1.)
        self.depth = np.full((3, 4), 2., np.float32)
        self.cfg = dict(min_depth_m=.15, max_depth_m=5., erode_px=0, voxel_m=0.,
                        outlier_neighbors=0, outlier_std=1.)

    def run_project(self):
        return project(self.bgr, self.mask, self.depth, self.cal.rays(), self.cfg)

    def test_axes_mask_rgb_and_units(self):
        self.mask[0] = 0
        self.depth[1] = [0, np.nan, np.inf, -1.]
        self.depth[2] = [.01, 2., 2., 10.]
        masked, cloud = self.run_project()
        self.assertEqual(np.count_nonzero(masked), 2)
        np.testing.assert_allclose(cloud.xyz, [[0, .5, 2], [1, .5, 2]])
        msg = cloud_message(Header(), cloud)
        self.assertEqual((msg.width, msg.point_step, msg.row_step), (2, 16, 32))
        self.assertEqual(np.frombuffer(msg.data, '<u4')[3], 0x030201)
        self.assertEqual(info(Header(), self.cal).p[5], 4.)
        self.assertEqual(image(Header(), masked, '32FC1').step, 16)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'test.ply'
            cloud.save(path)
            self.assertEqual(len(path.read_bytes().split(b'end_header\n')[1]), 30)

    def test_empty(self):
        self.mask.fill(0)
        masked, cloud = self.run_project()
        self.assertFalse(masked.any())
        self.assertEqual(len(cloud_message(Header(), cloud).data), 0)

    def test_dimensions(self):
        with self.assertRaises(ValueError):
            Frame('auto', Header(), self.bgr, self.depth[:, :-1], self.cal)
        with self.assertRaises(ValueError):
            Calibration(4, 3, 0., 1., 1., 1.)

    def test_distortion(self):
        cal = Calibration(4, 3, 5., 5., 1., 1., (.05, .01, .002, .001, 0.))
        xyz = np.column_stack((cal.rays().reshape(-1, 2), np.ones(12)))
        pixels, _ = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), cal.matrix, np.array(cal.distortion))
        np.testing.assert_allclose(pixels.reshape(-1, 2), np.indices((3, 4))[::-1].reshape(2, -1).T, atol=1e-5)

    def test_filters(self):
        self.mask[:, 0] = 0
        self.cfg['erode_px'] = 1
        self.assertEqual(len(self.run_project()[1].xyz), 6)
        self.cfg['voxel_m'] = 3.
        self.assertEqual(len(self.run_project()[1].xyz), 2)
        self.cfg.update(voxel_m=0., outlier_neighbors=2)
        self.depth[-1, -1] = 5.
        self.assertLess(len(self.run_project()[1].xyz), 6)


def test_realman_filter_preserves_pixel_colors_and_rejects_remote_cluster():
    from yolo.pointcloud import FILTER_DEFAULTS
    depth = np.ones((32, 32), np.float32)
    depth[:5, :5] = 1.2
    depth[20, 20] = 1.8
    bgr = np.random.default_rng(42).integers(0, 256, (*depth.shape, 3), dtype=np.uint8)
    cfg = dict(**FILTER_DEFAULTS, min_depth_m=.15, max_depth_m=5., erode_px=0,
               voxel_m=0., outlier_neighbors=0)
    rays = Calibration(32, 32, 800, 800, 16, 16).rays()
    def run():
        return project(bgr, np.ones_like(depth, np.uint8), depth, rays, cfg)
    masked, cloud = run()
    np.testing.assert_array_equal(masked > 0, depth == 1.)
    np.testing.assert_array_equal(cloud.rgb, bgr[masked > 0][:, ::-1])
    cfg['max_object_points'] = 100
    masked, cloud = run()
    assert len(cloud.xyz) == np.count_nonzero(masked) == 100
    np.testing.assert_array_equal(cloud.xyz, run()[1].xyz)
    cfg.update(min_object_points=1200, max_object_points=0)
    assert not run()[0].any()
