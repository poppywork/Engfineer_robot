"""Optional viewer in the existing PyQt6 environment."""
import os
from pathlib import Path
import sys

# Qt WebEngine on this hybrid Wayland desktop otherwise selects Mesa llvmpipe,
# which does not expose WebGL2. Limit PRIME settings to this viewer process.
if (os.environ.get('XDG_SESSION_TYPE') == 'wayland' and os.environ.get('DISPLAY')
        and Path('/proc/driver/nvidia/gpus').is_dir()):
    os.environ.setdefault('QT_QPA_PLATFORM','xcb')
    os.environ.setdefault('__NV_PRIME_RENDER_OFFLOAD','1')
    os.environ.setdefault('__GLX_VENDOR_LIBRARY_NAME','nvidia')

from PyQt6.QtCore import QUrl
from PyQt6.QtWidgets import QApplication
from PyQt6.QtWebEngineCore import QWebEngineProfile, QWebEnginePage
from PyQt6.QtWebEngineWidgets import QWebEngineView

if __name__ == '__main__':
    app = QApplication(['GraspGenX'])
    profile = QWebEngineProfile(app)
    view = QWebEngineView()
    view.setPage(QWebEnginePage(profile,view))
    view.resize(1460,920)
    view.setWindowTitle('GraspGenX | ' + (sys.argv[2] if len(sys.argv)>2 else '抓取人工复核'))
    view.load(QUrl(sys.argv[1]))
    view.show()
    app.exec()
