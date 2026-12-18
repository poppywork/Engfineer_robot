"""URDF kinematics and the exact EnginerrUp DMDriver wire convention. NumPy only."""
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

ARM = tuple(f"joint_{i}" for i in range(1, 7))
FINGERS = ("joint_gripper_up", "joint_gripper_down")
COMMAND_SIGNS = np.array([1, -1, -1, 1, 1, -1])
FEEDBACK_SIGNS = np.array([-1, -1, -1, -1, 1, 1])


def vector(text):
    return np.array([float(x) for x in text.split()])


def rotation(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * skew + (1 - math.cos(angle)) * (skew @ skew)


UNITS = (('EnergyUnit', 'energyunit_xy'),
         ('EnergyUnit2', 'energyunit2_xy'))


def unit_poses(config, vertices):
    """Place each configured CAD mesh upright just above the table."""
    poses = {}
    for name, key in UNITS:
        if config.get(key) is None:
            continue
        pose = np.eye(4)
        pose[:2, 3] = config[key]
        lowest = (vertices.reshape(-1, 3) @ pose[2, :3]).min()
        pose[2, 3] = config['table_size'][2] - lowest + .003
        poses[name] = pose
    return poses


def origin(element):
    value = element.find("origin")
    out = np.eye(4)
    if value is not None:
        out[:3, 3] = vector(value.get("xyz", "0 0 0"))
        r, p, y = vector(value.get("rpy", "0 0 0"))
        out[:3, :3] = rotation([0, 0, 1], y) @ rotation([0, 1, 0], p) @ rotation([1, 0, 0], r)
    return out


class Model:
    def __init__(self, urdf, tcp_offset=(0, 0, .14)):
        self.path = Path(urdf)
        root = ET.parse(urdf).getroot()
        joints = {j.get("name"): j for j in root.findall("joint")}
        self.joints = {name: joints[name] for name in (*ARM, *FINGERS)}
        names = {"base_link", *(j.find("child").get("link") for j in self.joints.values())}
        self.links = {link.get("name"): link for link in root.findall("link") if link.get("name") in names}
        self.lower = np.array([float(joints[n].find("limit").get("lower")) for n in ARM])
        self.upper = np.array([float(joints[n].find("limit").get("upper")) for n in ARM])
        self.velocity = np.array([float(joints[n].find("limit").get("velocity")) for n in ARM])
        self.tcp = np.eye(4)
        self.tcp[:3, 3] = tcp_offset

    def frames(self, q, grip=0.0):
        result = {"base_link": np.eye(4)}
        for name, value in zip((*ARM, *FINGERS), (*q, grip, -grip)):
            joint = self.joints[name]
            motion = np.eye(4)
            axis = vector(joint.find("axis").get("xyz"))
            if joint.get("type") == "prismatic":
                motion[:3, 3] = axis * value
            else:
                motion[:3, :3] = rotation(axis, value)
            result[joint.find("child").get("link")] = (
                result[joint.find("parent").get("link")] @ origin(joint) @ motion)
        return result

    def fk(self, q):
        return self.frames(q)["link_6"] @ self.tcp

    def valid(self, q):
        q = np.asarray(q, dtype=float)
        return q.shape == (6,) and np.isfinite(q).all() and np.all(q >= self.lower) and np.all(q <= self.upper)

    def ik(self, position, orientation, seed):
        """Bounded damped least squares; verify the full pose before accepting."""
        rng = np.random.default_rng(7)
        for initial in [seed, *rng.uniform(self.lower, self.upper, (24, 6))]:
            q = np.clip(np.asarray(initial, dtype=float), self.lower + 1e-6, self.upper - 1e-6)
            for _ in range(220):
                frames = self.frames(q)
                pose = frames["link_6"] @ self.tcp
                error = np.r_[np.asarray(position) - pose[:3, 3],
                              .5 * sum(np.cross(pose[:3, i], orientation[:, i]) for i in range(3))]
                if np.linalg.norm(error[:3]) < .0003 and np.linalg.norm(pose[:3, :3] - orientation) < .005:
                    return q
                jacobian = np.empty((6, 6))
                for i, name in enumerate(ARM):
                    joint = self.joints[name]
                    frame = frames[joint.find("parent").get("link")] @ origin(joint)
                    axis = frame[:3, :3] @ vector(joint.find("axis").get("xyz"))
                    jacobian[:, i] = np.r_[np.cross(axis, pose[:3, 3] - frame[:3, 3]), axis]
                step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + np.eye(6) * .0004, error)
                q = np.clip(q + step * min(1., .12 / max(np.max(np.abs(step)), 1e-9)), self.lower, self.upper)
        raise ValueError(f"No IK solution for TCP {np.asarray(position).tolist()}")


def decode_command(values):
    """Inverse of DMDriver::setTargetPositionRadian, in URDF radians."""
    return np.asarray(values, dtype=float) * COMMAND_SIGNS


def encode_feedback(values):
    """Inverse of the position decoding in DMDriver's ArmStateData callback."""
    return np.asarray(values, dtype=float) * FEEDBACK_SIGNS
