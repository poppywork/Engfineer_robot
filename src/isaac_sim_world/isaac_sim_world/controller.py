"""ROS 2 bridge for the physical simulation, optionally emulating EnginerrUp's MCU."""
import json
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String, Header
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory

from .model import ARM, FINGERS, Model, decode_command, encode_feedback
from .transport import ControllerBusy, request, socket_path


class Controller(Node):
    def __init__(self):
        super().__init__("isaac_virtual_controller")
        self.path = self.declare_parameter("socket", socket_path()).value
        self.mode = self.declare_parameter("mode", "direct").value
        self.publish_joints = self.declare_parameter("publish_joint_states", True).value
        urdf = self.declare_parameter("urdf", "").value
        self.model = Model(urdf)
        self.state, self.trajectory = None, None
        self.grip = 0.
        self.last_warning = 0.
        if self.mode not in ("direct", "mcu"):
            raise ValueError("mode must be direct or mcu")
        self.joints = self.create_publisher(JointState, "/joint_states", 10)
        self.clock = self.create_publisher(Clock, "/clock", 10)
        self.status = self.create_publisher(String, "/isaac_sim/status", 10)
        self.create_service(Trigger, "/isaac_sim/pick", self.pick)
        self.create_service(Trigger, "/isaac_sim/stop", self.stop)
        if self.mode == "mcu":
            try:
                from rmctrl_msgs.msg import ArmCtrlData, ArmStateData
            except ImportError as exc:
                raise RuntimeError("MCU mode needs rmctrl_msgs from EnginerrUp; see README build command") from exc
            self.state_type = ArmStateData
            self.feedback = self.create_publisher(ArmStateData, "/joint_state_sub_from_mcu", 10)
            self.create_subscription(ArmCtrlData, "/joint_cmd_from_moveit2", self.mcu_command, 10)
        else:
            topic = self.declare_parameter("trajectory_topic", "/isaac_sim/joint_trajectory").value
            self.create_subscription(JointTrajectory, topic, self.on_trajectory, 10)
            self.create_subscription(Bool, "/isaac_sim/close_gripper", self.on_gripper, 10)
        self.timer = self.create_timer(.01, self.tick)
        self.get_logger().info(f"Virtual controller mode={self.mode}, socket={self.path}")

    def warn(self, error):
        if time.monotonic() - self.last_warning > 3:
            self.get_logger().warning(str(error))
            self.last_warning = time.monotonic()

    def send(self, q, grip):
        request(self.path, {"op": "command", "q": list(map(float, q)), "grip": float(grip)}, timeout=.2)

    def pick(self, _request, response):
        if self.mode == "mcu":
            response.success, response.message = False, "Use direct mode for the demo; MCU mode is controlled by ros2_control"
            return response
        try:
            request(self.path, {"op": "demo"}, timeout=.2)
            self.trajectory = None
            response.success, response.message = True, "Pick accepted; result on /isaac_sim/status"
        except (OSError, ValueError) as exc:
            response.success, response.message = False, str(exc)
        return response

    def stop(self, _request, response):
        self.trajectory = None
        try:
            request(self.path, {"op": "stop"}, timeout=.2)
            response.success, response.message = True, "Holding measured joint positions"
        except (OSError, ValueError) as exc:
            response.success, response.message = False, str(exc)
        return response

    def mcu_command(self, message):
        if not self.state:
            return
        try:
            if message.auto_state != 1:
                request(self.path, {"op": "stop"}, timeout=.2)
                return
            if message.gripper_ctrl not in (0, 1):
                raise ValueError("Invalid binary gripper_ctrl")
            q = decode_command([getattr(message, f"joint{i}_position") for i in range(1, 7)])
            self.send(q, -.03 if message.gripper_ctrl else 0.)
        except (OSError, ValueError) as exc:
            self.warn(exc)

    def on_gripper(self, message):
        if not self.state or self.state["demo"] == "running":
            return
        self.grip = -.03 if message.data else 0.
        try:
            request(self.path, {"op": "gripper", "grip": self.grip}, timeout=.2)
        except (OSError, ValueError) as exc:
            self.warn(exc)

    def on_trajectory(self, message):
        try:
            if not self.state or self.state["demo"] == "running":
                raise ValueError("Wait for idle simulation before sending a trajectory")
            if set(message.joint_names) != set(ARM) or len(message.joint_names) != 6 or not message.points:
                raise ValueError("Trajectory requires joint_1 through joint_6 and at least one point")
            if message.header.stamp.sec or message.header.stamp.nanosec:
                raise ValueError("Use zero header stamp: trajectories start when received")
            order = [message.joint_names.index(name) for name in ARM]
            positions, times = [self.state["q"]], [0.]
            for point in message.points:
                if len(point.positions) != 6:
                    raise ValueError("Every trajectory point requires six positions")
                q = np.asarray(point.positions)[order]
                seconds = point.time_from_start.sec + point.time_from_start.nanosec * 1e-9
                if not self.model.valid(q) or seconds <= times[-1]:
                    raise ValueError("Joint limits or strictly increasing positive point times violated")
                if np.any(np.abs(q - positions[-1]) / (seconds - times[-1]) > self.model.velocity + 1e-6):
                    raise ValueError("Trajectory segment exceeds URDF velocity limits")
                positions.append(q.tolist())
                times.append(seconds)
            # Keep squeeze force during a lift, even if contact stops the fingers early.
            if self.grip != -.03:
                self.grip = float(np.clip(self.state["grip"], -.03, 0.))
            self.trajectory = (self.state["time"], np.asarray(times), np.asarray(positions))
        except ValueError as exc:
            self.get_logger().error(str(exc))

    def tick(self):
        try:
            state = request(self.path, {"op": "state"}, timeout=.2)
            if not state["ready"]:
                return
            self.state = state
            stamp = Clock().clock
            nanoseconds = round(state["time"] * 1e9)
            stamp.sec, stamp.nanosec = divmod(nanoseconds, 10**9)
            self.clock.publish(Clock(clock=stamp))
            if self.publish_joints:
                self.joints.publish(JointState(
                    header=Header(stamp=stamp, frame_id="base_link"),
                    name=list(ARM + FINGERS), position=state["q"] + [state["grip"], -state["grip"]],
                    velocity=state["velocity"] + [0., 0.]))
            state["moving"] = self.trajectory is not None
            self.status.publish(String(data=json.dumps(state, allow_nan=False)))
            if self.mode == "mcu":
                feedback = self.state_type()
                for i, (q, velocity) in enumerate(zip(encode_feedback(state["q"]), encode_feedback(state["velocity"])), 1):
                    setattr(feedback, f"joint{i}_position", float(q))
                    setattr(feedback, f"joint{i}_velocity", float(velocity))
                feedback.auto_state = 1
                # The wider waist stops the fingers before the empty-gripper threshold.
                feedback.gripper_state = int(state["grip"] < -.015 or len(state["contacts"]) == 2)
                feedback.arm_ctrl_mode = 0
                self.feedback.publish(feedback)
            if self.trajectory:
                start, times, points = self.trajectory
                elapsed = state["time"] - start
                target = [np.interp(elapsed, times, points[:, i]) for i in range(6)]
                try:
                    self.send(target, self.grip)
                    delivered = True
                except ControllerBusy as exc:
                    # A transient queue stall must not discard the active trajectory.
                    self.warn(exc)
                    delivered = False
                if delivered and elapsed >= times[-1]:
                    self.trajectory = None
        except (OSError, ValueError, KeyError) as exc:
            self.state, self.trajectory = None, None
            self.warn(exc)


def main():
    rclpy.init()
    node = None
    try:
        node = Controller()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node:
            node.destroy_node()
        rclpy.try_shutdown()
