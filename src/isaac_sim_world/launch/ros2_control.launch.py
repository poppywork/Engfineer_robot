"""Reuse the unmodified EnginerrUp hardware plugin and standard trajectory actions."""
from pathlib import Path
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def setup(context):
    share = Path(get_package_share_directory("isaac_sim_world"))
    description = Path(get_package_share_directory("rm_description"))
    # Fail early if the optional original plugin/messages have not been built.
    get_package_share_directory("rm_hardware")
    get_package_share_directory("rmctrl_msgs")
    root = ET.parse(description / "urdf/engineer_camera.urdf").getroot()
    control = ET.SubElement(root, "ros2_control", name="EngineerIsaac", type="system")
    hardware = ET.SubElement(control, "hardware")
    ET.SubElement(hardware, "plugin").text = "arm_hardware/ArmHardwareInterface"
    for name in [*(f"joint_{i}" for i in range(1, 7)), "joint_gripper_up"]:
        joint = ET.SubElement(control, "joint", name=name)
        ET.SubElement(joint, "command_interface", name="position")
        ET.SubElement(joint, "state_interface", name="position")
    urdf = ET.tostring(root, encoding="unicode").replace("../meshes/", str(description / "meshes") + "/")
    path = LaunchConfiguration("socket").perform(context)
    world = IncludeLaunchDescription(PythonLaunchDescriptionSource(str(share / "launch/world.launch.py")),
        launch_arguments={"headless": LaunchConfiguration("headless"), "mode": "mcu",
                          "publish_joint_states": "false", "socket": path}.items())
    waiter = Node(package="isaac_sim_world", executable="wait_ready", arguments=["--socket", path])
    manager = Node(package="controller_manager", executable="ros2_control_node", output="screen",
                   parameters=[{"robot_description": urdf, "use_sim_time": True}, str(share / "config/controllers.yaml")])
    spawner = Node(package="controller_manager", executable="spawner", output="screen",
                   arguments=["joint_state_broadcaster", "arm_controller", "gripper_controller", "--controller-manager-timeout", "30"])

    def start_control(event, _context):
        if event.returncode:
            return [EmitEvent(event=Shutdown(reason="Isaac startup failed"))]
        return [manager, spawner]

    return [RegisterEventHandler(OnProcessExit(target_action=waiter, on_exit=start_control)),
            RegisterEventHandler(OnProcessExit(target_action=manager, on_exit=[EmitEvent(event=Shutdown(reason="Controller manager exited"))])),
            world, waiter]


def generate_launch_description():
    from isaac_sim_world.transport import socket_path
    return LaunchDescription([DeclareLaunchArgument("headless", default_value="false"),
                              DeclareLaunchArgument("socket", default_value=socket_path()), OpaqueFunction(function=setup)])
