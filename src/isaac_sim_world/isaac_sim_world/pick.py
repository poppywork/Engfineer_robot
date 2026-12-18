"""Exercise the original ros2_control actions with a checked tabletop pick/release."""
import json
from pathlib import Path
import time

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectoryPoint

from .demo import PickDemo
from .model import ARM, Model


class PickClient(Node):
    def __init__(self):
        super().__init__("isaac_pick_client")
        share = Path(get_package_share_directory("isaac_sim_world"))
        config_path = self.declare_parameter("config", str(share / "config/world.json")).value
        self.config = json.loads(Path(config_path).read_text())
        urdf = Path(get_package_share_directory("rm_description")) / "urdf/engineer_camera.urdf"
        self.model = Model(urdf, self.config["tcp_offset"])
        self.state = None
        self.create_subscription(String, "/isaac_sim/status", self.receive, 10)
        self.arm = ActionClient(self, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory")
        self.gripper = ActionClient(self, FollowJointTrajectory, "/gripper_controller/follow_joint_trajectory")

    def receive(self, message):
        self.state = json.loads(message.data)

    def wait(self, seconds):
        end = self.state["time"] + seconds
        deadline = time.monotonic() + seconds * 4 + 5
        while self.state["time"] < end:
            rclpy.spin_once(self, timeout_sec=.1)
            if time.monotonic() > deadline:
                raise TimeoutError("Simulation stopped advancing")

    def move(self, client, names, positions, seconds):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(names)
        point = JointTrajectoryPoint(positions=list(map(float, positions)))
        point.time_from_start.sec = int(seconds)
        point.time_from_start.nanosec = round((seconds % 1) * 1e9)
        goal.trajectory.points = [point]
        future = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5)
        if not future.done() or not future.result().accepted:
            raise RuntimeError("Trajectory goal was not accepted")
        handle = future.result()
        result = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result, timeout_sec=seconds * 4 + 5)
        if not result.done():
            client_future = handle.cancel_goal_async()
            rclpy.spin_until_future_complete(self, client_future, timeout_sec=2)
            raise TimeoutError("Trajectory execution timed out")
        feedback = result.result().result
        if feedback.error_code:
            raise RuntimeError(f"Trajectory failed: {feedback.error_code}: {feedback.error_string}")

    def run(self):
        for client in (self.arm, self.gripper):
            if not client.wait_for_server(timeout_sec=20):
                raise RuntimeError("Start ros2_control.launch.py before this client")
        deadline = time.monotonic() + 10
        while not self.state:
            rclpy.spin_once(self, timeout_sec=.1)
            if time.monotonic() > deadline:
                raise TimeoutError("No /isaac_sim/status")
        initial = self.state["object_position"][2]
        plan = PickDemo(self.model, self.config, self.state["q"], self.state["object_position"])
        self.move(self.gripper, ["joint_gripper_up"], [0.], 1.)
        for name, duration, q, grip in plan.phases:
            self.get_logger().info(name)
            if name in ("close", "release"):
                self.move(self.gripper, ["joint_gripper_up"], [grip], duration)
                self.wait(.3)
            elif name == "hold":
                self.wait(duration)
                lift = self.state["object_position"][2] - initial
                if lift < .10 or len(self.state.get("contacts", [])) != 2:
                    raise RuntimeError("Energy unit was not held 10 cm above the table with both fingers")
            else:
                self.move(self.arm, ARM, q, duration)
        report = {"success": plan.released_on_table(self.state["object_position"], self.state["contacts"]), "lift_m": lift,
                  "final_object_position": self.state["object_position"], "controller": "EnginerrUp/rm_hardware"}
        print("MCU_PICK_RESULT " + json.dumps(report), flush=True)
        if not report["success"]:
            raise RuntimeError("Released energy unit did not return to the table")


def main():
    rclpy.init()
    node = PickClient()
    try:
        node.run()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
