"""Emulate an SDK pipeline to check pairing, depth units, color and shutdown."""
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from std_msgs.msg import Header

from yolo.orbbec_camera import aligned_frames


class StreamTest(unittest.TestCase):
    def test_pair(self):
        import pyorbbecsdk as ob
        vendor = MagicMock()
        vendor.read_text.return_value = '2bc5'
        pipe, rgb, z, pair = (MagicMock() for _ in range(4))
        rgb.get_format.return_value = ob.OBFormat.RGB
        z.get_format.return_value = ob.OBFormat.Y16
        for frame in (rgb, z):
            frame.get_width.return_value = 2
            frame.get_height.return_value = 1
        rgb.get_data.return_value = np.array([1, 2, 3, 4, 5, 6], np.uint8)
        z.get_data.return_value = np.array([2500, 65535], np.uint16)
        z.get_depth_scale.return_value = .5
        rgb.get_system_timestamp.side_effect = [100, 200]
        z.get_system_timestamp.side_effect = [160, 201]
        pair.get_color_frame.return_value = rgb
        pair.get_depth_frame.return_value = z
        pipe.wait_for_frames.return_value = pair
        pipe.get_camera_param.return_value = SimpleNamespace(
            rgb_intrinsic=SimpleNamespace(width=2, height=1, fx=1., fy=1., cx=1., cy=0.),
            rgb_distortion=SimpleNamespace(**dict.fromkeys('k1 k2 k3 k4 k5 k6 p1 p2'.split(), 0.)))
        cfg = dict(width=2, height=1, fps=30, max_skew_ms=35)
        with patch('yolo.orbbec_camera.Path.glob', return_value=[vendor]), patch.object(ob, 'Context'), \
                patch.object(ob, 'Pipeline', return_value=pipe), patch.object(ob, 'Config') as config:
            frames = aligned_frames(cfg, Header, lambda: True, MagicMock())
            frame = next(frames)
            frames.close()
            config.return_value.set_align_mode.assert_called_once_with(ob.OBAlignMode.SW_MODE)
            self.assertEqual(pipe.wait_for_frames.call_count, 2)
            pipe.stop.assert_called_once()
            np.testing.assert_array_equal(frame.bgr[0, 0], [3, 2, 1])
            np.testing.assert_allclose(frame.depth, [[1.25, 0.]])
