from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    defaults = get_package_share_directory('grasp_generation') + '/config/node.yaml'
    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=defaults),
        DeclareLaunchArgument('gripper_config', default_value=''),
        Node(package='grasp_generation', executable='grasp_generation', output='screen',
             parameters=[LaunchConfiguration('params_file'), {
                 'gripper_config': ParameterValue(LaunchConfiguration('gripper_config'), value_type=str)
             }]),
    ])
