"""Publish all derived products with the same acquisition header."""
from array import array

import numpy as np
from rclpy.qos import QoSProfile
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField


def binary(data):
    buf = array('B')
    buf.frombytes(memoryview(np.ascontiguousarray(data)).cast('B') if data.size else b'')
    return buf


def image(header, data, encoding):
    h, w = data.shape[:2]
    return Image(header=header, height=h, width=w, encoding=encoding,
                 step=data.nbytes // h, data=binary(data))


def info(header, cal):
    k = cal.matrix
    return CameraInfo(header=header, width=cal.width, height=cal.height,
                      distortion_model='rational_polynomial' if len(cal.distortion) == 8 else 'plumb_bob',
                      d=list(map(float, cal.distortion)), k=k.ravel().tolist(),
                      r=np.eye(3).ravel().tolist(), p=np.column_stack((k, np.zeros(3))).ravel().tolist())


def cloud_message(header, cloud):
    fields = [PointField(name=n, offset=i*4, datatype=PointField.FLOAT32, count=1)
              for i, n in enumerate(('x', 'y', 'z', 'rgb'))]
    count = len(cloud.xyz)
    return PointCloud2(header=header, height=1, width=count, fields=fields, is_dense=True,
                       point_step=16, row_step=count*16, data=binary(cloud.packed()))


class Topics:
    def __init__(self, node):
        def publisher(kind, name):
            return node.create_publisher(kind, name, QoSProfile(depth=1))
        self.color = publisher(Image, '/camera/color/image_raw')
        self.depth = publisher(Image, '/camera/depth/aligned')
        self.intrinsics = publisher(CameraInfo, '/camera/color/camera_info')
        self.mask = publisher(Image, '/yolo/mask')
        self.masked = publisher(Image, '/yolo/masked_depth')
        self.cloud = publisher(PointCloud2, '/yolo/target_cloud')
        self.overlay = publisher(Image, '/yolo/segmentation')

    def publish(self, frame, mask, masked, cloud):
        header = frame.header
        self.color.publish(image(header, frame.bgr, 'bgr8'))
        self.mask.publish(image(header, mask, 'mono8'))
        if frame.depth is not None:
            self.intrinsics.publish(info(header, frame.cal))
            self.depth.publish(image(header, frame.depth, '32FC1'))
            self.masked.publish(image(header, masked, '32FC1'))
            self.cloud.publish(cloud_message(header, cloud))
        if self.overlay.get_subscription_count():
            data = frame.bgr.copy()
            active = mask > 0
            data[active] = .6 * data[active] + .4 * np.array([180, 235, 46])
            self.overlay.publish(image(header, data, 'bgr8'))
