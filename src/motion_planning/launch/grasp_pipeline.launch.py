from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    nodes = []
    for name in ('grasp_generation', 'motion_planning'):
        path = get_package_share_directory(name) + '/launch/' + name + '.launch.py'
        nodes.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(path),
            launch_arguments={'gripper_config': LaunchConfiguration('gripper_config'),
                              'params_file': get_package_share_directory(name) + '/config/node.yaml'}.items()))
    return LaunchDescription([DeclareLaunchArgument('gripper_config', default_value=''), *nodes])
