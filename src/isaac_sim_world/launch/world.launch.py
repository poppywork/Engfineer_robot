"""Standalone GUI/physics plus an optional ROS virtual controller."""
from pathlib import Path
import json
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, RegisterEventHandler, EmitEvent
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def setup(context):
    def value(name):
        return LaunchConfiguration(name).perform(context)
    package = Path(get_package_share_directory("isaac_sim_world"))
    description = Path(get_package_share_directory("rm_description"))
    from isaac_sim_world.mount import robot_xml
    urdf = description / "urdf/engineer_camera.urdf"
    if value("mode") == "mcu" and value("demo").lower() == "true":
        raise ValueError("MCU mode must use demo:=false so ros2_control has exclusive command ownership")
    arguments = ["--urdf", str(urdf), "--config", value("config"), "--socket", value("socket")]
    for flag in ("headless", "demo", "camera"):
        if value(flag).lower() == "true":
            arguments.append("--" + flag)
    world = Node(package="isaac_sim_world", executable="world", name="isaac_world", arguments=arguments, output="screen")
    nodes = [world, RegisterEventHandler(OnProcessExit(target_action=world, on_exit=[EmitEvent(event=Shutdown(reason="Isaac world exited"))]))]
    if value("bridge").lower() == "true":
        nodes.append(Node(package="isaac_sim_world", executable="controller", output="screen", parameters=[{
            "socket": value("socket"), "mode": value("mode"), "urdf": str(urdf),
            "trajectory_topic": value("trajectory_topic"), "publish_joint_states": value("publish_joint_states").lower() == "true"}]))
        nodes.append(Node(package="robot_state_publisher", executable="robot_state_publisher", output="screen",
                          parameters=[{"robot_description": robot_xml(urdf) if value("camera").lower() == "true" else urdf.read_text().replace("../meshes/", str(description / "meshes") + "/"), "use_sim_time": True}]))
        base = json.loads(Path(value("config")).read_text())["base_position"]
        nodes.append(Node(package="tf2_ros", executable="static_transform_publisher",
                          arguments=["--x", str(base[0]), "--y", str(base[1]), "--z", str(base[2]),
                                     "--frame-id", "world", "--child-frame-id", "base_link"]))
    return nodes


def generate_launch_description():
    from isaac_sim_world.transport import socket_path
    package = Path(get_package_share_directory("isaac_sim_world"))
    defaults = {"headless": "false", "camera": "false", "demo": "false", "bridge": "true", "mode": "direct",
                "publish_joint_states": "true", "trajectory_topic": "/isaac_sim/joint_trajectory",
                "socket": socket_path(), "config": str(package / "config/world.json")}
    return LaunchDescription([*(DeclareLaunchArgument(name, default_value=default) for name, default in defaults.items()), OpaqueFunction(function=setup)])
