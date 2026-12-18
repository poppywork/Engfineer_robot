"""Live Orbbec preview. S captures the displayed pair, Q finishes pending writes."""
import os
from pathlib import Path
import sys
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Thread
from time import monotonic

sys.path.append('/usr/lib/python3/dist-packages')
import cv2
import numpy as np
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W
import rclpy
from std_msgs.msg import Header

from yolo.orbbec_camera import aligned_frames
from .bag import default_root, write_frame

# OpenCV bundles a different Qt build. Use the system plugins with PyQt5.
os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = C.QLibraryInfo.location(C.QLibraryInfo.PluginsPath)
os.environ.pop('QT_QPA_FONTDIR', None)

STYLE = """
QWidget {background:#101924; color:#edf3fb; font:14px 'Noto Sans CJK SC';}
QLabel#title {font-size:23px; font-weight:bold;}
QLabel#secondary {color:#a8bbce; font-size:13px;}
QLabel#status {color:#53e1c4; font-weight:bold;}
QLabel#display {background:#060b12; color:#8da5bc; border-radius:7px;}
QLabel#count {font-size:19px; font-weight:bold; color:#65e3ce;}
QPushButton {background:#24364a; border:1px solid #40556d; padding:11px 24px; border-radius:7px;}
QPushButton:hover {background:#344b63;}
QPushButton#save {background:#4ed6ba; color:#092722; font-weight:bold; border:none;}
QPushButton#save:hover {background:#79e8d2;}
QPushButton#save:disabled {color:#8498ab; background:#223041;}
"""


def label(text, style=''):
    item = W.QLabel(text)
    item.setObjectName(style)
    item.setTextFormat(C.Qt.PlainText)
    return item


def depth_colors(depth):
    # Fixed range for comparable previews. The bag always stores original metres.
    valid = np.isfinite(depth) & (depth > 0)
    value = np.where(valid, np.clip((2.-depth)/1.85, 0, 1), 0.)
    colors = cv2.applyColorMap((value*255).astype(np.uint8), cv2.COLORMAP_TURBO)
    colors[~valid] = 0
    return colors


def display(widget, bgr):
    data = np.ascontiguousarray(bgr)
    h, w = data.shape[:2]
    img = G.QImage(data.data, w, h, data.strides[0], G.QImage.Format_BGR888)
    widget.setPixmap(G.QPixmap.fromImage(img).scaled(widget.size(), C.Qt.KeepAspectRatio,
                                                     C.Qt.SmoothTransformation))


class Recorder(W.QWidget):
    def __init__(self, node):
        super().__init__()
        self.node = node
        self.root = Path(node.declare_parameter('save_dir', str(default_root())).value).expanduser().resolve()
        self.cfg = {k: node.declare_parameter(k, v).value for k, v in
                    dict(width=640, height=480, fps=30, max_skew_ms=35,
                         frame_id='camera_color_optical_frame').items()}
        self.stop = Event()
        self.latest = self.shown = None
        self.issue = '正在连接相机…'
        self.total = 0
        self.pending = []
        self.writes = ThreadPoolExecutor(max_workers=1)
        self.setWindowTitle('RGB-D 单帧录制  |  ROS 2 Bag')
        self.setStyleSheet(STYLE)
        self.resize(1250, 680)
        self.setMinimumSize(860, 520)
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(14)
        top = W.QHBoxLayout()
        top.addWidget(label('RGB-D 单帧录制', 'title'))
        top.addWidget(label('    ROS 2 BAG    /    ORBBEC', 'secondary'))
        top.addStretch()
        self.status = label(self.issue, 'status')
        top.addWidget(self.status)
        layout.addLayout(top)
        pair = W.QGridLayout()
        pair.setHorizontalSpacing(16)
        pair.setVerticalSpacing(8)
        self.panes = []
        for i, (name, desc) in enumerate([('彩色图', 'BGR8'), ('对齐深度图', '近  0.15 m  ·  远  2.0 m    /    黑色为无效深度')]):
            head = W.QHBoxLayout()
            head.addWidget(label(name))
            head.addStretch()
            head.addWidget(label(desc, 'secondary'))
            pair.addLayout(head, 0, i)
            pane = label('等待相机画面', 'display')
            pane.setAlignment(C.Qt.AlignCenter)
            pane.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
            pair.addWidget(pane, 1, i)
            pair.setColumnStretch(i, 1)
            self.panes.append(pane)
        pair.setRowStretch(1, 1)
        layout.addLayout(pair, 1)
        actions = W.QHBoxLayout()
        self.count = label('本次已保存  0 帧', 'count')
        actions.addWidget(self.count)
        actions.addStretch()
        self.save_button = W.QPushButton('S    保存当前帧')
        self.save_button.setObjectName('save')
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self.save)
        quit_button = W.QPushButton('Q    退出')
        quit_button.clicked.connect(self.close)
        for b in (self.save_button, quit_button):
            b.setFocusPolicy(C.Qt.NoFocus)
            actions.addWidget(b)
        layout.addLayout(actions)
        self.notice = label('每次保存一个独立的 Bag，包含彩色图、对齐深度图和相机内参。')
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)
        location = label('保存位置    '+str(self.root), 'secondary')
        location.setTextInteractionFlags(C.Qt.TextSelectableByMouse)
        layout.addWidget(location)
        for key, fn in [('S', self.save), ('Q', self.close)]:
            shortcut = W.QShortcut(G.QKeySequence(key), self)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(fn)
        self.camera = Thread(target=self.read, daemon=True)
        self.camera.start()
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(25)

    def read(self):
        def running():
            return rclpy.ok() and not self.stop.is_set()

        def stamp():
            return Header(stamp=self.node.get_clock().now().to_msg(), frame_id=self.cfg['frame_id'])

        while running():
            try:
                start, count, fps = monotonic(), 0, 0.
                with closing(aligned_frames(self.cfg, stamp, running, self.node.get_logger())) as frames:
                    for frame in frames:
                        now = monotonic()
                        count += 1
                        if now-start >= 1.:
                            fps = count/(now-start)
                            start, count = now, 0
                        self.latest = (frame, now, fps)
            except Exception as exc:
                self.latest = None
                self.issue = str(exc)
                if running():
                    self.node.get_logger().warning(self.issue, throttle_duration_sec=10.)
                    self.stop.wait(1.)

    def refresh(self):
        if not rclpy.ok():
            self.close()
            return
        rclpy.spin_once(self.node, timeout_sec=0.)
        while self.pending and self.pending[0].done():
            job = self.pending.pop(0)
            try:
                path = job.result()
                self.total += 1
                self.count.setText(f'本次已保存  {self.total} 帧')
                self.notice.setText(f'已保存    {path.name}    ·    彩色图  /  对齐深度图  /  相机内参')
                self.node.get_logger().info('已保存 '+str(path))
            except Exception as exc:
                self.notice.setText(f'保存失败    {exc}')
                self.node.get_logger().error(str(exc))
        latest = self.latest
        online = latest is not None and monotonic()-latest[1] < 1.
        self.save_button.setEnabled(online)
        if not online:
            self.shown = None
            self.status.setText('等待相机连接')
            for pane in self.panes:
                pane.setText(self.issue if latest is None else '帧已过期，正在重连')
            return
        if latest is self.shown:
            return
        frame, _, fps = latest
        display(self.panes[0], frame.bgr)
        display(self.panes[1], depth_colors(frame.depth))
        self.shown = latest
        rate = f'{fps:.1f} FPS' if fps else '正在测帧率'
        self.status.setText(f'●  相机在线     {frame.cal.width} × {frame.cal.height}     {rate}')

    def save(self):
        if self.shown is None or monotonic()-self.shown[1] >= 1. or self.latest is None:
            self.notice.setText('暂无有效的 RGB-D 帧，请等待相机就绪')
            return
        self.pending.append(self.writes.submit(write_frame, self.root, self.shown[0]))
        self.notice.setText('正在写入 ROS 2 Bag…')

    def closeEvent(self, event):
        self.timer.stop()
        self.stop.set()
        self.camera.join()
        self.writes.shutdown(wait=True)
        for job in self.pending:
            if job.exception():
                self.node.get_logger().error(f'保存失败 {job.exception()}')
            else:
                self.node.get_logger().info('已保存 '+str(job.result()))
        event.accept()


def main():
    rclpy.init()
    node = rclpy.create_node('bag_recorder')
    app = W.QApplication([sys.argv[0]])
    try:
        window = Recorder(node)
        window.show()
        app.exec_()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
