"""A completed directory contains exactly one RGB-D frame and its calibration."""
from pathlib import Path
from tempfile import TemporaryDirectory

from ament_index_python.packages import get_package_prefix
from rclpy.serialization import serialize_message
import rosbag2_py as bag

from yolo.rgbd_topics import image, info


def default_root():
    prefix = Path(get_package_prefix('data_recorder'))
    workspace = prefix.parent if prefix.name == 'install' else prefix.parents[1]
    return workspace/'data/rosbags'


def write_frame(root, frame):
    root.mkdir(parents=True, exist_ok=True)
    ids = [int(p.name[6:]) for p in root.glob('frame_*') if p.name[6:].isdigit()]
    name = f'frame_{max(ids, default=0)+1:04d}'
    target = root/name
    header = frame.header
    stamp_ns = header.stamp.sec*10**9 + header.stamp.nanosec
    topics = [
        ('/camera/color/image_raw', 'Image', image(header, frame.bgr, 'bgr8')),
        ('/camera/depth/aligned', 'Image', image(header, frame.depth, '32FC1')),
        ('/camera/color/camera_info', 'CameraInfo', info(header, frame.cal)),
    ]
    # Keep incomplete bags out of the frame list. Store relative db3 paths.
    with TemporaryDirectory(prefix='.recording-', dir=root) as temp:
        folder = Path(temp)/name
        writer = bag.SequentialWriter()
        writer.open(bag.StorageOptions(uri=str(folder), storage_id='sqlite3'),
                    bag.ConverterOptions('cdr', 'cdr'))
        try:
            for topic, kind, message in topics:
                writer.create_topic(bag.TopicMetadata(name=topic, type='sensor_msgs/msg/'+kind,
                                                       serialization_format='cdr'))
                writer.write(topic, serialize_message(message), stamp_ns)
        finally:
            writer.close()
        if not (folder/'metadata.yaml').is_file() or not list(folder.glob('*.db3')):
            raise OSError('ROS 2 Bag 未完成写入')
        if target.exists():
            raise FileExistsError(target)
        folder.rename(target)
    return target
