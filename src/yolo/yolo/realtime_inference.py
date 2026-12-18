"""Headless RGB-D inference with optional Qt visualization."""
import os
import sys
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Thread
from time import monotonic


def main():
    env = Path.home() / '.local/share/energy-lora'
    python = env / 'bin/python'
    if not python.exists():
        raise SystemExit(f'缺少 YOLO26 运行环境 {python}')
    if Path(sys.prefix) != env:
        os.execv(str(python), [str(python), '-s', '-m', 'yolo.realtime_inference', *sys.argv[1:]])
    sys.path.append('/usr/lib/python3/dist-packages')
    os.environ.update(YOLO_CONFIG_DIR=str(env / 'ultralytics-config'), YOLO_OFFLINE='true',
                      YOLO_AUTOINSTALL='false', OMP_NUM_THREADS='4')
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from .camera_capture import default_directory
    rclpy.init()
    node = rclpy.create_node('realtime_inference')
    try:
        from .pointcloud import FILTER_DEFAULTS
        defaults = dict(**FILTER_DEFAULTS, source='auto', visualize=False, width=640, height=480, fps=30, imgsz=640,
                        confidence=0.5, model='', save_dir='', frame_id='camera_color_optical_frame',
                        max_skew_ms=35, min_depth_m=.15, max_depth_m=6., erode_px=1,
                        voxel_m=0., outlier_neighbors=0, outlier_std=2.)
        cfg = {k: node.declare_parameter(k, v).value for k, v in defaults.items()}
        if not (0 <= cfg['confidence'] <= 1 and 0 <= cfg['min_depth_m'] < cfg['max_depth_m']
                and min(cfg[k] for k in ('erode_px', 'voxel_m', 'outlier_neighbors',
                                         'outlier_std', 'max_skew_ms')) >= 0):
            raise ValueError('请检查深度、置信度和滤波参数')
        root = default_directory().parents[1]
        cfg['model'] = Path(cfg['model'] or root / 'models/energy_best.pt').expanduser()
        cfg['save_dir'] = Path(cfg['save_dir'] or root / 'results').expanduser()
        if cfg['visualize']:
            from .inference_gui import run
            run(node, cfg, Pipeline)
        else:
            with closing(Pipeline(node, cfg)) as pipeline:
                while rclpy.ok():
                    rclpy.spin_once(node, timeout_sec=.2)
                    if pipeline.error:
                        raise RuntimeError(pipeline.error)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


@dataclass
class Prediction:
    frame: object
    objects: list
    elapsed: float
    mask: object
    masked: object
    cloud: object


def extract(pred, shape, visualize):
    import numpy as np
    mask = np.zeros(shape, np.uint8)
    objects = []
    if pred.masks is not None and len(pred.boxes):
        boxes = pred.boxes.data.cpu().numpy()
        i = int(boxes[:, 4].argmax())
        pixels = pred.masks.data[i].cpu().numpy()
        if pixels.shape != shape:
            raise ValueError('模型掩码尺寸与彩色图不一致')
        mask[pixels > .5] = 255
        if visualize:
            for box, pts in zip(boxes, pred.masks.xy):
                if len(pts) >= 3:
                    objects.append((pred.names[int(box[-1])], float(box[4]), box[:4], pts))
    return mask, objects


class Pipeline:
    def __init__(self, node, cfg):
        from .rgbd_topics import Topics
        self.node, self.cfg = node, cfg
        self.log = node.get_logger()
        self.topics = Topics(node)
        self.camera = cfg['source'] if cfg['source'].startswith('/dev/video') else 'auto'
        self.source = cfg['source']
        self.confidence = cfg['confidence']
        self.stop = Event()
        self.paused = False
        self.frame = self.result = None
        self.status = '正在连接'
        self.device = '正在加载模型'
        self.error = ''
        self.threads = [Thread(target=self.worker, args=(target,)) for target in (self.capture, self.infer)]
        for thread in self.threads:
            thread.start()

    def worker(self, target):
        try:
            target()
        except Exception as exc:
            import traceback
            if not self.stop.is_set():
                self.error = f'{target.__name__} 失败：{exc}'
                self.log.error(traceback.format_exc())
                self.stop.set()

    def close(self):
        self.stop.set()
        for thread in self.threads:
            thread.join()

    def header(self):
        from std_msgs.msg import Header
        return Header(stamp=self.node.get_clock().now().to_msg(), frame_id=self.cfg['frame_id'])

    def capture(self):
        from .orbbec_camera import aligned_frames, load_frame
        while not self.stop.is_set():
            source = self.source
            if source != self.camera:
                try:
                    frame = load_frame(source, self.header())
                    self.status = 'RGB-D 回放' if frame.depth is not None else '图片模式 · 无深度'
                    self.frame = frame
                except (ValueError, OSError, KeyError) as exc:
                    if not self.cfg['visualize']:
                        raise
                    self.status = str(exc)
                    self.frame = None
                while self.source == source and not self.stop.wait(.1):
                    pass
                continue
            def running():
                return self.source == source and not self.stop.is_set()
            try:
                if source == 'auto':
                    frames = aligned_frames(self.cfg, self.header, running, self.log)
                else:
                    frames = self.video_frames(source, running)
                with closing(frames):
                    for frame in frames:
                        self.status = '奥比中光 RGB-D' if frame.depth is not None else '彩色预览 · 无深度'
                        self.frame = frame
            except ImportError:
                raise
            except Exception as exc:
                self.frame = None
                self.status = str(exc)
                self.log.warning(f'{exc}，正在重试', throttle_duration_sec=10.)
                self.stop.wait(1)

    def video_frames(self, source, running):
        import cv2
        from .orbbec_camera import Frame
        cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
        try:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            for key, prop in [('width', cv2.CAP_PROP_FRAME_WIDTH), ('height', cv2.CAP_PROP_FRAME_HEIGHT),
                              ('fps', cv2.CAP_PROP_FPS)]:
                cap.set(prop, self.cfg[key])
            while running():
                ok, image = cap.read()
                if not ok:
                    raise RuntimeError(f'无法读取 {source}')
                yield Frame(source, self.header(), image)
        finally:
            cap.release()

    def infer(self):
        import torch
        import rclpy
        from ultralytics import YOLO
        from .pointcloud import project
        gpu = torch.cuda.is_available()
        model = YOLO(self.cfg['model'], task='segment')
        kwargs = dict(device=0 if gpu else 'cpu', quantize=16 if gpu else None, verbose=False,
                      imgsz=self.cfg['imgsz'], retina_masks=True)
        model.to('cuda:0' if gpu else 'cpu')
        self.device = 'CUDA:0' if gpu else 'CPU'
        self.log.info(f"模型就绪 {self.cfg['model']}  {self.device}  visualize={self.cfg['visualize']}")
        previous = last_conf = cal = None
        while not self.stop.is_set() and rclpy.ok():
            frame, conf = self.frame, self.confidence
            if self.paused or frame is None or frame.source != self.source:
                self.stop.wait(.02)
                continue
            if frame is previous and conf == last_conf:
                self.stop.wait(.01)
                continue
            previous, last_conf = frame, conf
            start = monotonic()
            pred = model.predict(frame.bgr, conf=conf, **kwargs)[0]
            mask, objects = extract(pred, frame.bgr.shape[:2], self.cfg['visualize'])
            masked = cloud = None
            if frame.depth is not None:
                if cal != frame.cal:
                    cal = frame.cal
                    rays = cal.rays()
                masked, cloud = project(frame.bgr, mask, frame.depth, rays, self.cfg)
            elapsed = (monotonic() - start) * 1000
            if (self.paused or self.source != frame.source or self.confidence != conf
                    or self.frame is None or self.stop.is_set() or not rclpy.ok()):
                continue
            self.result = Prediction(frame, objects, elapsed, mask, masked, cloud)
            self.topics.publish(frame, mask, masked, cloud)
            if frame.source != self.camera:
                size = len(cloud.xyz) if cloud is not None else '无深度'
                self.log.info(f'目标 {len(pred.boxes)} 个，点数 {size}，耗时 {elapsed:.1f} ms')


if __name__ == '__main__':
    main()
