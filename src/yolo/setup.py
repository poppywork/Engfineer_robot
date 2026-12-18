from setuptools import setup

setup(
    name='yolo',
    version='0.1.0',
    packages=['yolo'],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/yolo']),
        ('share/yolo', ['package.xml']),
        ('share/yolo/config', ['config/capture.yaml', 'config/inference.yaml']),
        ('share/yolo/launch', ['launch/capture.launch.py', 'launch/inference.launch.py']),
    ],
    install_requires=['setuptools'],
    entry_points={'console_scripts': ['camera_capture = yolo.camera_capture:main',
                                      'realtime_inference = yolo.realtime_inference:main']},
)
