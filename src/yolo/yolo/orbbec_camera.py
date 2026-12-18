"""One owned BGR image and its aligned metric depth, never paired by array size alone."""
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
from std_msgs.msg import Header

from .pointcloud import Calibration


@dataclass
class Frame:
    source: str
    header: Header
    bgr: np.ndarray
    depth: np.ndarray = None
    cal: Calibration = None

    def __post_init__(self):
        if self.bgr is None or self.bgr.dtype != np.uint8 or self.bgr.shape[2:] != (3,):
            raise ValueError('需要 BGR8 图像')
        if self.depth is not None:
            if (self.cal is None or self.depth.shape != self.bgr.shape[:2] or
                    self.depth.shape != (self.cal.height, self.cal.width)):
                raise ValueError('深度未对齐到彩色图，拒绝生成点云')


def load_frame(source, header):
    if Path(source).suffix.lower() != '.npz':
        return Frame(source, header, cv2.imread(source))
    with np.load(source, allow_pickle=False) as data:
        bgr = data['bgr']
        h, w = bgr.shape[:2]
        fx, fy, cx, cy = data['intrinsics']
        cal = Calibration(w, h, fx, fy, cx, cy, tuple(data.get('distortion', np.zeros(5))))
        return Frame(source, header, bgr, data['depth_m'].astype(np.float32), cal)


def decode_color(ob, frame):
    h, w = frame.get_height(), frame.get_width()
    fmt = frame.get_format()
    buf = np.frombuffer(frame.get_data(), dtype=np.uint8)
    if fmt == ob.OBFormat.MJPG:
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if fmt in (ob.OBFormat.NV12, ob.OBFormat.NV21, ob.OBFormat.I420):
        code = {ob.OBFormat.NV12: cv2.COLOR_YUV2BGR_NV12, ob.OBFormat.NV21: cv2.COLOR_YUV2BGR_NV21,
                ob.OBFormat.I420: cv2.COLOR_YUV2BGR_I420}[fmt]
        return cv2.cvtColor(buf.reshape(h * 3 // 2, w), code)
    if fmt == ob.OBFormat.RGB:
        return cv2.cvtColor(buf.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
    if fmt == ob.OBFormat.BGR:
        return buf.reshape(h, w, 3).copy()
    if fmt in (ob.OBFormat.YUYV, ob.OBFormat.YUY2):
        return cv2.cvtColor(buf.reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUY2)
    if fmt == ob.OBFormat.UYVY:
        return cv2.cvtColor(buf.reshape(h, w, 2), cv2.COLOR_YUV2BGR_UYVY)
    raise ValueError(f'未支持的彩色格式 {fmt}')


def calibration(params):
    k, d = params.rgb_intrinsic, params.rgb_distortion
    return Calibration(k.width, k.height, k.fx, k.fy, k.cx, k.cy,
                       (d.k1, d.k2, d.p1, d.p2, d.k3, d.k4, d.k5, d.k6))


def aligned_frames(cfg, header, running, log):
    # Avoid spinning up the native SDK and its USB watcher while unplugged.
    for vendor in Path('/sys/bus/usb/devices').glob('*/idVendor'):
        try:
            if vendor.read_text().strip() == '2bc5':
                break
        except FileNotFoundError:
            continue
    else:
        raise RuntimeError('等待奥比中光 RGB-D 相机')
    import pyorbbecsdk as ob
    ob.Context.set_logger_level(ob.OBLogLevel.WARNING)
    ob.Context.set_logger_to_file(ob.OBLogLevel.WARNING, str(Path.home() / '.ros/log'))
    ctx = ob.Context()
    devices = ctx.query_devices()
    if devices.get_count() == 0:
        raise RuntimeError('等待奥比中光 RGB-D 相机')
    device = devices.get_device_by_index(0)
    pipe = ob.Pipeline(device)
    color = pipe.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
    depth = pipe.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
    config = ob.Config()
    # Prefer a bandwidth-friendly MJPEG profile for USB 2.0.
    try:
        cp = color.get_video_stream_profile(cfg['width'], cfg['height'], ob.OBFormat.MJPG, cfg['fps'])
    except Exception:
        cp = None
    if cp is None:
        cp = color.get_default_video_stream_profile()
    dp = depth.get_default_video_stream_profile()
    config.enable_stream(cp)
    config.enable_stream(dp)
    config.set_align_mode(ob.OBAlignMode.SW_MODE)
    try:
        pipe.enable_frame_sync()
    except Exception as exc:
        log.warning(f'设备不支持帧同步，按系统时间戳检查帧对：{exc}')
    pipe.start(config)
    try:
        cal = calibration(pipe.get_camera_param())
        log.info(f'软件深度对齐已启动，彩色 {cp}，深度 {dp}，内参 {cal}')
        last = monotonic()
        while running():
            pair = pipe.wait_for_frames(200)
            if monotonic() - last > 5:
                raise RuntimeError('5 秒未收到时间匹配的 RGB-D 帧')
            if pair is None:
                continue
            rgb, z = pair.get_color_frame(), pair.get_depth_frame()
            if rgb is None or z is None:
                continue
            tc, td = rgb.get_system_timestamp(), z.get_system_timestamp()
            if min(tc, td) <= 0 or abs(tc - td) > cfg['max_skew_ms']:
                continue
            if z.get_format() not in (ob.OBFormat.Y16, ob.OBFormat.Z16):
                raise ValueError(f'需要 16 位深度，收到 {z.get_format()}')
            stamp = header()
            scale = z.get_depth_scale() * .001  # SDK value scale is millimetres per unit
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError('无效深度单位')
            raw = np.frombuffer(z.get_data(), dtype='<u2').reshape(z.get_height(), z.get_width())
            meters = raw.astype(np.float32) * scale
            meters[raw == 65535] = 0
            last = monotonic()
            yield Frame('auto', stamp, decode_color(ob, rgb), meters, cal)
    finally:
        pipe.stop()
