"""Collect original RGB frames from the Orbbec UVC interface."""

from datetime import datetime
from pathlib import Path
from time import monotonic

import cv2
import rclpy
from rclpy.node import Node

WINDOW = 'YOLO | Orbbec RGB'


def find_camera():
    for video in sorted(Path('/sys/class/video4linux').glob('video*')):
        if (video / 'index').read_text().strip() != '0':
            continue
        for parent in video.resolve().parents:
            if (parent / 'idVendor').exists():
                ids = [(parent / key).read_text().strip()
                       for key in ('idVendor', 'idProduct')]
                if ids == ['2bc5', '0511']:
                    return '/dev/' + video.name
                break
    raise RuntimeError('未找到奥比中光彩色相机 (2bc5:0511)，请检查 USB 连接')


def default_directory():
    # Support both symlink builds and a local colcon install.
    for parent in Path(__file__).resolve().parents:
        if (parent / 'resource/yolo').is_file():
            return parent / 'datasets/raw'
        if (parent / 'src/yolo/resource/yolo').is_file():
            return parent / 'src/yolo/datasets/raw'
    raise RuntimeError('未找到源码目录，请通过 save_dir 指定保存路径')


def capture(node):
    log = node.get_logger()
    device = node.declare_parameter('device', 'auto').value
    width = node.declare_parameter('width', 1920).value
    height = node.declare_parameter('height', 1080).value
    rate = node.declare_parameter('fps', 30).value
    path = node.declare_parameter('save_dir', '').value
    directory = Path(path).expanduser().resolve() if path else default_directory()
    directory.mkdir(parents=True, exist_ok=True)
    if device == 'auto':
        device = find_camera()
    camera = cv2.VideoCapture(device, cv2.CAP_V4L2)
    try:
        if not camera.isOpened():
            raise RuntimeError(f'无法打开 {device}，请检查设备权限和占用情况')
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        camera.set(cv2.CAP_PROP_FPS, rate)
        log.info(f'{device}  图片目录 {directory}')
        start = monotonic()
        frames = saved = 0
        fps = until = 0.0
        status = ''
        while rclpy.ok():
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError('读取彩色画面失败，请检查 USB 连接或降低分辨率')
            h, w = frame.shape[:2]
            if frames == 0 and fps == 0:
                log.info(f'实际采集尺寸 {w}x{h}')
            now = monotonic()
            frames += 1
            if now - start >= 1:
                fps = frames / (now - start)
                frames, start = 0, now

            # Keep all text outside the photo, on a separate preview strip.
            view = cv2.resize(frame, (960, round(h * 960 / w)), interpolation=cv2.INTER_LINEAR)
            view = cv2.copyMakeBorder(view, 0, 52, 0, 0, cv2.BORDER_CONSTANT,
                                      value=(35, 28, 22))
            y = view.shape[0] - 19
            info = f'{w} x {h}     {fps:.1f} FPS     Saved {saved}'
            cv2.putText(view, info, (18, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.62, (245, 245, 245), 1, cv2.LINE_AA)
            hint = status if now < until else '[S] Save PNG     [Q] Quit'
            cv2.putText(view, hint, (565, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.62, (140, 235, 95), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1)
            if key in (ord('q'), ord('Q')) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord('s'), ord('S')):
                target = directory / datetime.now().strftime('rgb_%Y%m%d_%H%M%S_%f.png')
                try:
                    if not cv2.imwrite(str(target), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                        raise OSError(f'写入失败 {target}')
                except (cv2.error, OSError) as error:
                    log.error(str(error))
                    status = 'Save failed - check terminal'
                else:
                    saved += 1
                    log.info(f'已保存 {target}')
                    status = 'Saved PNG     [Q] Quit'
                until = monotonic() + 1.2
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main(args=None):
    rclpy.init(args=args)
    node = Node('camera_capture')
    try:
        capture(node)
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, cv2.error) as error:
        node.get_logger().error(str(error))
        return 1
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
