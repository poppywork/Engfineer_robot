"""Arm-mounted RTX RGB-D, workcell inference, simulation-only execution."""
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, RegisterEventHandler, Shutdown
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from isaac_sim_world.transport import socket_path


def generate_launch_description():
    package = Path(get_package_share_directory('isaac_sim_world'))
    defaults = {'config': str(package/'config/world.json'), 'socket': socket_path(),
                'headless': 'false', 'exit_on_done': 'false', 'output_dir': ''}
    args = {k: LaunchConfiguration(k) for k in defaults}
    world = IncludeLaunchDescription(PythonLaunchDescriptionSource(str(package/'launch/world.launch.py')),
        launch_arguments={'config': args['config'], 'socket': args['socket'], 'camera': 'true',
                          'mode': 'direct', 'headless': args['headless']}.items())
    camera = Node(package='isaac_sim_world', executable='vision', output='screen',
                  parameters=[{'socket': args['socket']}],
                  remappings=[('/grasp_control/segment', '/isaac_sim/segment')],
                  on_exit=Shutdown(reason='RGB-D camera exited'))
    pick = Node(package='isaac_sim_world', executable='auto_pick', output='screen',
                parameters=[{'config': args['config'], 'use_sim_time': True,
                             'output_dir': ParameterValue(args['output_dir'], value_type=str)}])
    done = RegisterEventHandler(OnProcessExit(target_action=pick,
        on_exit=[Shutdown(reason='Automatic pick finished')]), condition=IfCondition(args['exit_on_done']))
    return LaunchDescription([*(DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()),
                              world, camera, done, pick])
