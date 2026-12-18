"""Interactive Isaac simulation using the grasp_control RViz panel."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, Shutdown
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from isaac_sim_world.mount import robot_xml
from isaac_sim_world.transport import socket_path


def generate_launch_description():
    world = Path(get_package_share_directory('isaac_sim_world'))
    control = Path(get_package_share_directory('grasp_control'))
    urdf = Path(get_package_share_directory('rm_description'))/'urdf/engineer_camera.urdf'
    defaults = dict(config=str(world/'config/world.json'), socket=socket_path(),
                    headless='false', rviz='true', save_root='')
    args = {key: LaunchConfiguration(key) for key in defaults}
    simulation = IncludeLaunchDescription(PythonLaunchDescriptionSource(str(world/'launch/world.launch.py')),
        launch_arguments=dict(config=args['config'], socket=args['socket'], mode='direct', camera='true',
                              demo='false', headless=args['headless']).items())
    camera = Node(package='isaac_sim_world', executable='vision', output='screen',
                  parameters=[{'socket': args['socket'], 'live': True}],
                  remappings=[('/grasp_control/segment', '/isaac_sim/segment')],
                  on_exit=Shutdown(reason='仿真相机退出'))
    coordinator = Node(package='isaac_sim_world', executable='workcell', output='screen',
                  parameters=[{'use_sim_time': True, 'source': 'isaac', 'config': args['config'],
                               'save_root': ParameterValue(args['save_root'], value_type=str)}],
                  remappings=[('/grasp_control/segment', '/isaac_sim/segment')],
                  on_exit=Shutdown(reason='工作台退出'))
    display = Node(package='robot_state_publisher', executable='robot_state_publisher',
                   namespace='grasp_control', parameters=[{'use_sim_time': True,
                   'robot_description': robot_xml(urdf), 'frame_prefix': 'gc_model/'}],
                   remappings=[('joint_states', '/grasp_control/display_joints')])
    rviz = Node(package='rviz2', executable='rviz2', output='screen',
                arguments=['-d', str(control/'config/control.rviz')], parameters=[{'use_sim_time': True}],
                # Use the Isaac host's RTX GPU instead of Mesa software rendering for live clouds.
                additional_env={'__NV_PRIME_RENDER_OFFLOAD': '1', '__GLX_VENDOR_LIBRARY_NAME': 'nvidia'},
                condition=IfCondition(args['rviz']), on_exit=Shutdown(reason='工作台窗口关闭'))
    return LaunchDescription([*(DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()),
                              simulation, camera, coordinator, display, rviz])
