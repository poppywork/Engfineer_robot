from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config = Path(get_package_share_directory('yolo')) / 'config/inference.yaml'
    return LaunchDescription([
        DeclareLaunchArgument('source', default_value='auto',
                              description='auto (Orbbec RGB-D), aligned .npz, /dev/videoN or image (2D)'),
        DeclareLaunchArgument('visualize', default_value='false', choices=['true', 'false']),
        Node(package='yolo', executable='realtime_inference', output='screen',
             parameters=[str(config), {
                 'source': ParameterValue(LaunchConfiguration('source'), value_type=str),
                 'visualize': ParameterValue(LaunchConfiguration('visualize'), value_type=bool),
             }])
    ])
