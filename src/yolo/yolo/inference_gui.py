"""Qt viewer. All window and painting operations run on the main thread."""
import os
from datetime import datetime
from time import monotonic

import cv2
import numpy as np
import rclpy
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W

# OpenCV wheels export their own incompatible Qt plugins on import.
os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = C.QLibraryInfo.location(C.QLibraryInfo.PluginsPath)
os.environ.pop('QT_QPA_FONTDIR', None)

STYLE = """
QWidget {background:#10151d;color:#e5edf6;font:14px 'Noto Sans CJK SC';}
QLabel#headline {font-size:21px;font-weight:bold;}
QLabel#accent {color:#5eead4;font-weight:bold;}
QLabel#quiet {color:#a8b9cc;}
QLabel#screen {background:#070b11;color:#acc0d6;border:1px solid #283443;border-radius:10px;font-size:17px;}
QFrame#panel {background:#18212d;border-radius:10px;}
QFrame#panel QLabel, QCheckBox, QSlider {background:transparent;}
QLabel#count {font-size:31px;font-weight:bold;color:#5eead4;}
QPushButton {border:1px solid #35445a;background:#202c3c;padding:9px 15px;border-radius:7px;}
QPushButton:hover {background:#31425a;}
QPushButton#save {background:#5eead4;color:#092824;font-weight:bold;}
QPushButton:disabled {background:#1c2734;color:#8797af;}
QSlider::groove:horizontal {background:#39475c;height:5px;border-radius:2px;}
QSlider::sub-page:horizontal {background:#5eead4;}
QSlider::handle:horizontal {background:#b9fff4;width:14px;margin:-5px 0;border-radius:7px;}
QCheckBox {spacing:8px;}
QCheckBox::indicator {background:#334358;border-radius:4px;width:15px;height:15px;}
QCheckBox::indicator:checked {background:#5eead4;border:3px solid #246d69;width:9px;height:9px;}
"""


def label(text='', name=''):
    widget = W.QLabel(text)
    widget.setObjectName(name)
    widget.setTextFormat(C.Qt.PlainText)
    return widget


def annotate(result, masks, boxes):
    raw, objects = result.frame.bgr, result.objects
    out = raw.copy()
    color = (180, 235, 46)
    centers = []
    if masks and objects:
        overlay = raw.copy()
        overlay[result.mask > 0] = color
        cv2.addWeighted(overlay, .34, raw, .66, 0, out)
    for name, score, box, pts in objects:
        x, y, right, bottom = map(int, box)
        m = cv2.moments(pts)
        center = ((int(m['m10']/m['m00']), int(m['m01']/m['m00'])) if m['m00']
                  else ((x+right)//2, (y+bottom)//2))
        centers.append(center)
        if masks:
            cv2.polylines(out, [pts.astype(np.int32)], True, color, 2, cv2.LINE_AA)
        if boxes:
            cv2.rectangle(out, (x, y), (right, bottom), color, 2)
            text = f'{name}  {score:.1%}'
            width = cv2.getTextSize(text, 0, .8, 2)[0][0] + 16
            tx = max(0, min(x, raw.shape[1]-width))
            ty = max(36, y)
            cv2.rectangle(out, (tx, ty-36), (tx+width, ty), color, -1)
            cv2.putText(out, text, (tx+8, ty-9), 0, .8, (16, 28, 23), 2, cv2.LINE_AA)
        cv2.drawMarker(out, center, (0, 0, 0), cv2.MARKER_CROSS, 33, 6)
        cv2.drawMarker(out, center, (255, 255, 255), cv2.MARKER_CROSS, 31, 2)
    return out, centers


class Viewer(W.QWidget):
    def __init__(self, pipeline):
        super().__init__()
        self.p = pipeline
        self.last = self.image = None
        self.tick, self.frames, self.fps = monotonic(), 0, 0.
        self.setWindowTitle('Energy  |  YOLO26 实时分割')
        self.resize(1230, 765)
        self.setMinimumSize(870, 610)
        self.setStyleSheet(STYLE)
        outer = W.QVBoxLayout(self)
        outer.setContentsMargins(22, 18, 22, 18)
        outer.setSpacing(15)
        header = W.QHBoxLayout()
        header.addWidget(label('ENERGY   /   实时实例分割', 'headline'))
        header.addStretch()
        self.status = label('', 'accent')
        header.addWidget(self.status)
        outer.addLayout(header)
        body = W.QHBoxLayout()
        body.setSpacing(16)
        outer.addLayout(body, 1)
        self.screen = label('', 'screen')
        self.screen.setAlignment(C.Qt.AlignCenter)
        self.screen.setWordWrap(True)
        self.screen.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        body.addWidget(self.screen, 1)
        panel = W.QFrame()
        panel.setObjectName('panel')
        panel.setFixedWidth(250)
        body.addWidget(panel)
        side = W.QVBoxLayout(panel)
        side.setContentsMargins(20, 18, 20, 18)
        side.setSpacing(12)
        side.addWidget(label('YOLO26x-seg   /   LoRA', 'accent'))
        self.device = label('', 'quiet')
        side.addWidget(self.device)
        side.addSpacing(10)
        side.addWidget(label('目标数量', 'quiet'))
        self.count = label('—', 'count')
        side.addWidget(self.count)
        self.detail = label('等待画面')
        self.detail.setWordWrap(True)
        side.addWidget(self.detail)
        side.addStretch()
        self.threshold = label()
        side.addWidget(self.threshold)
        self.slider = W.QSlider(C.Qt.Horizontal)
        self.slider.setRange(1, 99)
        self.slider.setValue(round(100 * self.p.confidence))
        self.slider.valueChanged.connect(self.set_threshold)
        self.set_threshold(self.slider.value())
        side.addWidget(self.slider)
        self.mask, self.box = W.QCheckBox('分割掩码     M'), W.QCheckBox('检测框         B')
        for cb in (self.mask, self.box):
            cb.setChecked(True)
            cb.toggled.connect(self.render)
            side.addWidget(cb)
        side.addSpacing(10)
        self.stats = label('', 'quiet')
        side.addWidget(self.stats)
        controls = W.QHBoxLayout()
        outer.addLayout(controls)
        for text, action in [('连接相机', self.camera), ('打开图片', self.open_file),
                             ('暂停   Space', self.pause), ('保存结果   S', self.save), ('退出   Q', self.close)]:
            btn = W.QPushButton(text)
            btn.setFocusPolicy(C.Qt.NoFocus)
            btn.clicked.connect(action)
            if action == self.pause:
                self.pause_button = btn
            if action == self.save:
                self.save_button = btn
                btn.setObjectName('save')
                btn.setEnabled(False)
            if action == self.close:
                controls.addStretch()
            controls.addWidget(btn)
        self.notice = label('相机断开后自动重试。图片模式可点击「连接相机」返回。', 'quiet')
        self.notice.setWordWrap(True)
        outer.addWidget(self.notice)
        for key, action in [('Q', self.close), ('S', self.save), ('Space', self.pause),
                            ('M', self.mask.toggle), ('B', self.box.toggle)]:
            shortcut = W.QShortcut(G.QKeySequence(key), self)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(action)
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(16)

    def set_threshold(self, value):
        self.p.confidence = value / 100
        self.threshold.setText(f'置信度阈值                   {value / 100:.2f}')

    def switch(self, source):
        self.p.paused = False
        self.slider.setEnabled(True)
        self.pause_button.setText('暂停   Space')
        if self.p.source == source:
            return
        self.p.source = source
        self.p.result = None
        self.last = self.image = None
        self.fps = self.frames = 0
        self.tick = monotonic()
        self.save_button.setEnabled(False)
        self.screen.setText('正在切换输入…')
        self.count.setText('—')
        self.detail.setText('等待画面')
        self.stats.clear()
        self.notice.setText('自动识别奥比中光相机' if source == 'auto' else source)

    def camera(self):
        self.switch(self.p.camera)

    def open_file(self):
        path, _ = W.QFileDialog.getOpenFileName(self, '选择图片', str(self.p.cfg['model'].parents[1]),
                                                '图片 (*.png *.jpg *.jpeg *.bmp *.npz)')
        if path:
            self.switch(path)

    def pause(self):
        if self.last is None:
            return
        self.p.paused = not self.p.paused
        self.pause_button.setText('继续   Space' if self.p.paused else '暂停   Space')
        self.slider.setEnabled(not self.p.paused)

    def save(self):
        if self.image is None:
            return
        folder = self.p.cfg['save_dir']
        path = folder / datetime.now().strftime('energy_%Y%m%d_%H%M%S_%f.png')
        try:
            folder.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(path), self.image):
                raise OSError('无法写入图片')
            saved = str(path)
            cloud = self.last.cloud
            if cloud is not None and len(cloud.xyz):
                ply = folder / 'pointcloud' / path.with_suffix('.ply').name
                ply.parent.mkdir(exist_ok=True)
                cloud.save(ply)
                saved += '  +  pointcloud/' + ply.name
            self.notice.setText(f'已保存   {saved}')
            self.p.log.info(f'已保存 {saved}')
        except (OSError, cv2.error) as exc:
            self.notice.setText(f'保存失败   {exc}')

    def update_frame(self):
        if not rclpy.ok():
            self.close()
            return
        p = self.p
        self.status.setText('已暂停' if p.paused else p.status)
        self.device.setText(p.device)
        if p.error or (p.frame is None and not p.paused):
            self.last = self.image = None
            self.screen.setText(p.error or (p.status + '\n\n接入相机后自动识别，或点击「打开图片」测试'))
            self.save_button.setEnabled(False)
            self.count.setText('—')
            self.detail.setText('等待画面')
            self.stats.clear()
            return
        result = p.result
        if p.paused or result is self.last or result is None or result.frame.source != p.source:
            return
        self.last = result
        self.frames += 1
        now = monotonic()
        if now - self.tick >= 1:
            self.fps = self.frames / (now - self.tick)
            self.tick, self.frames = now, 0
        self.render()

    def render(self):
        if self.last is None:
            return
        self.image, centers = annotate(self.last, self.mask.isChecked(), self.box.isChecked())
        objects = self.last.objects
        self.count.setText(str(len(objects)))
        if objects:
            i = max(range(len(objects)), key=lambda j: objects[j][1])
            x, y = centers[i]
            self.detail.setText(f'{objects[i][0]}     {objects[i][1]:.1%}\n最高置信度目标质心\nX  {x}     Y  {y}   px')
        else:
            self.detail.setText('未检测到目标')
        h, w = self.image.shape[:2]
        rate = f'{self.fps:.1f} FPS' if self.p.source == self.p.camera else '单张图片'
        self.stats.setText(f'{w} × {h}     {rate}\n识别耗时   {self.last.elapsed:.1f} ms')
        cloud = self.last.cloud
        if cloud is not None:
            median = f'{np.median(cloud.xyz[:, 2]):.3f} m' if len(cloud.xyz) else '—'
            self.stats.setText(self.stats.text() + f'\n点数   {len(cloud.xyz)}    Z   {median}')
        self.save_button.setEnabled(True)
        self.draw_image()

    def draw_image(self):
        if self.image is not None:
            view = dashboard(self.image, self.last) if self.last.cloud is not None else self.image
            h, w = view.shape[:2]
            img = G.QImage(view.data, w, h, view.strides[0], G.QImage.Format_BGR888)
            self.screen.setPixmap(G.QPixmap.fromImage(img.scaled(
                self.screen.size(), C.Qt.KeepAspectRatio, C.Qt.SmoothTransformation)))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.draw_image()


def run(node, options, pipeline_class):
    app = W.QApplication(['energy'])
    pipeline = pipeline_class(node, options)
    try:
        window = Viewer(pipeline)
        window.show()
        app.exec()
    finally:
        pipeline.close()


def dashboard(image, result):
    """RGB overlay, selected instance, depth heatmap and oblique XYZ projection."""
    h, w = image.shape[:2]
    mask = cv2.cvtColor(result.mask, cv2.COLOR_GRAY2BGR)
    z = result.masked
    valid = z > 0
    depth = np.zeros_like(image)
    if valid.any():
        lo, hi = np.percentile(z[valid], [2, 98])
        level = np.clip((z - lo) * 255 / max(.01, hi - lo), 0, 255).astype('uint8')
        depth = cv2.applyColorMap(255 - level, cv2.COLORMAP_TURBO)
        depth[~valid] = 0
    cloud = result.cloud
    points = np.full_like(image, (29, 21, 16))
    if len(cloud.xyz):
        x, y, z = cloud.xyz.T
        uv = np.column_stack((.866*x - .5*z, .18*x + .93*y + .31*z))
        low, high = np.percentile(uv, [1, 99], axis=0)
        scale = .8 * min(np.array([w, h]) / np.maximum(high-low, .001))
        px, py = np.rint((uv - (low+high)/2)*scale + (w/2, h/2)).astype(int).T
        inside = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        points[py[inside], px[inside]] = cloud.rgb[inside, ::-1]
    tiles = []
    for name, img in [('RGB', image), ('MASK', mask), ('DEPTH', depth), ('XYZ', points)]:
        tile = cv2.resize(img, (480, round(480*h/w)))
        cv2.rectangle(tile, (0, 0), (85, 26), (29, 21, 16), -1)
        cv2.putText(tile, name, (8, 19), 0, .55, (212, 234, 94), 1, cv2.LINE_AA)
        tiles.append(tile)
    return np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:])))
