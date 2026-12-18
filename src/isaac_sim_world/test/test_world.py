"""Check the physical robot's pose and its asymmetric original wire convention."""
import json
from pathlib import Path
import unittest
from types import SimpleNamespace
import yaml

import numpy as np

from isaac_sim_world.model import Model, COMMAND_SIGNS, FEEDBACK_SIGNS, decode_command, encode_feedback
from isaac_sim_world.demo import PickDemo
from isaac_sim_world.energy import fit_waist, side_goals
from isaac_sim_world.mount import mounted_robot, robot_xml
from isaac_sim_world.self_filter import SelfFilter, remove_robot
from isaac_sim_world.model import origin, unit_poses
from isaac_sim_world.transport import Exchange

PACKAGE = Path(__file__).resolve().parents[1]
URDF = PACKAGE.parent / "description/urdf/engineer_camera.urdf"


class WorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((PACKAGE / "config/world.json").read_text())
        cls.model = Model(URDF, cls.config["tcp_offset"])

    def test_original_driver_command_and_feedback_are_different(self):
        q = np.array([.2, .8, -1.2, .3, .4, -.2])
        np.testing.assert_allclose(decode_command(q * COMMAND_SIGNS), q)
        np.testing.assert_allclose(encode_feedback(q) * FEEDBACK_SIGNS, q)
        # This matters: reusing the command signs for feedback reverses joints 1, 4 and 6.
        self.assertFalse(np.array_equal(COMMAND_SIGNS, FEEDBACK_SIGNS))

    def test_floor_mount_and_separate_front_table(self):
        base = np.asarray(self.config["base_position"])
        mesh = self.model.links["base_link"].find("visual/geometry/mesh")
        vertices = np.fromfile(URDF.parent / mesh.get("filename"), offset=84,
                               dtype="3f4,(3,3)f4,u2")["f1"].reshape(-1, 3)
        table = np.asarray(self.config["table_size"])
        self.assertAlmostEqual(base[2] + vertices[:, 2].min(), 0., places=6)
        self.assertLess(base[0] + vertices[:, 0].max(), -table[0] / 2)
        np.testing.assert_allclose(table[:2], [.15, .42])
        np.testing.assert_allclose(self.config["energyunit_xy"], [0., -.14])
        np.testing.assert_allclose(self.config["energyunit2_xy"], [0., .11])
        self.assertAlmostEqual(table[2], .25)
        for key in ("energyunit_xy", "energyunit2_xy"):
            self.assertTrue(np.all(np.abs(self.config[key]) + .040 < table[:2] / 2))

    def test_energyunit_geometry_and_cad_mass(self):
        triangles = np.fromfile(PACKAGE / "assets/energyunit.stl", offset=84,
                                dtype="3f4,(3,3)f4,u2")["f1"].astype(float)
        vertices = triangles.reshape(-1, 3)
        np.testing.assert_allclose(np.ptp(vertices, axis=0), [.095, .095, .150], atol=.0002)
        a, b, c = triangles.transpose(1, 0, 2)
        volume = np.sum(a * np.cross(b, c)) / 6
        self.assertAlmostEqual(volume, .000303587, delta=.000001)
        self.assertAlmostEqual(self.config["energyunit_mass"], .303587, places=6)
        # The jaws can straddle the waist, but cannot descend over the cap.
        waist = vertices[np.abs(vertices[:, 2]) < .041]
        self.assertLess(np.ptp(waist[:, 1]), .09)
        self.assertGreater(np.ptp(vertices[:, 1]), .09)

    def test_pick_poses_are_reachable_within_actual_joint_limits(self):
        unit = np.array([*self.config["energyunit_xy"], self.config["table_size"][2] + .075])
        plan = PickDemo(self.model, self.config, self.config["home"], unit)
        for name, _, q, _ in plan.phases:
            self.assertTrue(self.model.valid(q))
            pose = self.model.fk(q)
            tcp = pose[:3, 3] + self.config["base_position"]
            if name in ("approach", "retreat"):
                self.assertLess(tcp[0], unit[0] - .065)
            else:
                np.testing.assert_allclose(tcp[:2], unit[:2], atol=.0003)
            if name == "close":
                self.assertLess(abs(tcp[2] - unit[2]), .005)
                self.assertGreater(abs(pose[1, 0]), .99)
                self.assertGreater(pose[0, 2], .99)
            if name == "hold":
                self.assertGreater(tcp[2] - unit[2], .15)
        self.assertFalse(plan.released_on_table(unit, {"link_gripper_up"}))
        self.assertFalse(plan.released_on_table(unit + [.06, 0., 0.], set()))

    def test_gripper_mimic_closes_both_fingers_toward_center(self):
        opened = self.model.frames(self.config["home"], 0.)
        closed = self.model.frames(self.config["home"], -.03)
        base = np.linalg.inv(opened["link_6"])
        up = (base @ closed["link_gripper_up"])[0, 3] - (base @ opened["link_gripper_up"])[0, 3]
        down = (base @ closed["link_gripper_down"])[0, 3] - (base @ opened["link_gripper_down"])[0, 3]
        self.assertAlmostEqual(up, -.03)
        self.assertAlmostEqual(down, .03)

    def test_initial_optical_frame_contains_entire_unit(self):
        self.assertEqual(self.config['home'], [0.]*6)
        self.assertIn('camera_post', robot_xml(URDF))
        root = mounted_robot(URDF)
        pose = self.model.frames(self.config['home'])['link_4']
        for name in ['joint_camera_mount', 'joint_camera_optical']:
            pose = pose @ origin(root.find(f"joint[@name='{name}']"))
        self.assertLess(pose[2, 2], -.29)
        self.assertGreater(pose[2, 3], .41)
        points = np.fromfile(PACKAGE/'assets/energyunit.stl', offset=84,
                             dtype='3f4,(3,3)f4,u2')['f1'].reshape(-1, 3)
        units = unit_poses(self.config, points)
        for name in ('EnergyUnit', 'EnergyUnit2'):
            np.testing.assert_allclose(units[name][:3, 2], [0, 0, 1], atol=1e-8)
        table = np.asarray(self.config['table_size'])
        bounds = {}
        for name, unit in units.items():
            world = points @ unit[:3, :3].T + unit[:3, 3]
            self.assertAlmostEqual(world[:, 2].min(), table[2]+.003)
            self.assertTrue(np.all(abs(world[:, :2]) < table[:2]/2))
            optical = (world-self.config['base_position']-pose[:3, 3]) @ pose[:3, :3]
            self.assertTrue(np.all(optical[:, 2] > .15))
            uv = 360*optical[:, :2]/optical[:, 2:] + [319.5, 239.5]
            self.assertTrue(np.all((uv > 5) & (uv < [635, 475])))
            bounds[name] = (uv[:, 0].min(), uv[:, 0].max())
        self.assertLess(bounds['EnergyUnit2'][1], bounds['EnergyUnit'][0])

    def test_padded_self_filter_matches_brute_force(self):
        desc = PACKAGE.parent/'description'
        robot = SelfFilter(desc)
        cal = SimpleNamespace(width=113, height=79, fx=62., fy=62., cx=56., cy=39.)
        v, u = np.indices((cal.height, cal.width))
        depth = np.random.default_rng(24).uniform(.03, .65, size=v.shape).astype('f4')
        xyz = np.stack([(u-cal.cx)*depth/cal.fx, (v-cal.cy)*depth/cal.fy, depth], axis=-1)
        spec = yaml.safe_load((desc/'config/engineer_camera_96.yml').read_text())['collision_spheres']
        radii = [ball['radius'] for group in spec.values() for ball in group]
        for joints in [np.zeros(8), np.array([.1, .7, -.3, .1, .4, -.2, -.015, .015])]:
            spheres = robot.spheres(joints)
            np.testing.assert_allclose(spheres[:, 3], np.array(radii)+.010)
            expected = depth.copy()
            for x, y, z, radius in spheres:
                expected[np.linalg.norm(xyz-[x, y, z], axis=2) <= radius] = 0.
            self.assertLess(np.count_nonzero(expected), depth.size)
            np.testing.assert_array_equal(remove_robot(depth, cal, spheres), expected)
        with self.assertRaises(ValueError):
            robot.spheres([0]*6)
        plan = yaml.safe_load((PACKAGE.parent/'motion_planning/config/engineer_robot.yaml').read_text())
        self.assertEqual(plan['robot_cfg']['kinematics']['collision_sphere_buffer'], 0.)

    def test_offset_partial_cloud_and_tcp(self):
        angle = np.linspace(2., 4.2, 300)
        arc = np.c_[np.cos(angle), np.sin(angle)]
        center = np.array([.421, -.011, .284203])
        def ring(radius, height):
            return center + np.c_[radius*arc, np.full(len(arc), height)]
        points = np.vstack([ring(.0475, .055), ring(.030, 0.), ring(.042, .075)])
        args = self.config['table_size'], self.config['base_position']
        np.testing.assert_allclose(fit_waist(points, *args), center, atol=.0001)
        for wrong in [points[:0], points+[0, 0, .10], points+[.07, 0, 0], points[300:]]:
            with self.assertRaises(ValueError):
                fit_waist(wrong, *args)
        grasp = np.eye(4)
        grasp[:3, 3] = center
        grasp[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
        [(rank, goal)] = side_goals([grasp], center, .117, .14)
        self.assertEqual(rank, 1)
        np.testing.assert_allclose(goal[:3, 3] + .023*goal[:3, 2], center)
        self.assertFalse(list(side_goals([], center, .117, .14)))

    def test_reject_invalid_or_competing_commands(self):
        exchange = Exchange(self.model)
        valid = {"op": "command", "q": self.config["home"], "grip": 0.}
        with self.assertRaisesRegex(ValueError, "not ready"):
            exchange.handle(valid)
        exchange.state["ready"] = True
        with self.assertRaisesRegex(ValueError, "camera"):
            exchange.handle({"op": "rgbd"})
        for q in ([0] * 5, [float("nan")] * 6, [10] * 6):
            with self.assertRaises(ValueError):
                exchange.handle({**valid, "q": q})
        for grip in (-.031, .001, float("nan")):
            with self.assertRaises(ValueError):
                exchange.handle({**valid, "grip": grip})
        exchange.handle(valid)
        self.assertEqual(exchange.queue.qsize(), 1)
        exchange.state["demo"] = "running"
        with self.assertRaisesRegex(ValueError, "Stop the demo"):
            exchange.handle(valid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
