from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import xacro


def generate_launch_description():
    config = Path(get_package_share_directory('grasp_control'))/'config'
    description = xacro.process_file(str(config/'display.xacro')).toxml()
    args = [DeclareLaunchArgument(k, default_value=v) for k, v in
            [('rviz', 'true'), ('source', 'auto'), ('save_root', ''), ('gripper_config', '')]]

    def arg(name):
        return ParameterValue(LaunchConfiguration(name), value_type=str)

    camera = Node(package='grasp_control', executable='camera', output='screen',
                  parameters=[{'source': arg('source')}])
    controller = Node(package='grasp_control', executable='controller', output='screen',
                      parameters=[{'save_root': arg('save_root'), 'gripper_config': arg('gripper_config'),
                                   'source': arg('source')}])
    robot = Node(package='robot_state_publisher', executable='robot_state_publisher',
                 namespace='grasp_control', output='screen',
                 parameters=[{'robot_description': description, 'frame_prefix': 'gc_model/',
                              'publish_frequency': 40.0}],
                 remappings=[('joint_states', '/grasp_control/display_joints')])
    rviz = Node(package='rviz2', executable='rviz2', output='screen',
                arguments=['-d', str(config/'control.rviz')],
                condition=IfCondition(LaunchConfiguration('rviz')))
    close = RegisterEventHandler(OnProcessExit(target_action=rviz, on_exit=[
        EmitEvent(event=Shutdown(reason='RViz closed'))]))
    return LaunchDescription([*args, camera, controller, robot, close, rviz])
