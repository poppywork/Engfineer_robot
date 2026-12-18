from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    config = Path(get_package_share_directory('yolo')) / 'config' / 'capture.yaml'
    return LaunchDescription([
        Node(package='yolo', executable='camera_capture',
             parameters=[str(config)], output='screen')
    ])
