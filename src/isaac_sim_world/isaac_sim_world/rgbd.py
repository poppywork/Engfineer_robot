"""On-demand, co-registered RTX colour and optical-axis depth at a frozen PhysX step."""
import ctypes
import io
from .mount import BRACKET, mounted_robot

import numpy as np
from pxr import Gf, UsdGeom, UsdRender
from omni.kit.widget.viewport.capture import MultiAOVByteCapture

from .model import origin, vector
from .scene import ROOT, box, set_transform

WIDTH, HEIGHT, FOCAL = 640, 480, 360.
NEAR, FAR = .02, 6.


def read_pixels(buffer, size, width, height):
    # Kit owns the PyCapsule and releases it as soon as the callback returns.
    if (width, height, size) != (WIDTH, HEIGHT, WIDTH * HEIGHT * 4):
        raise ValueError(f"Unexpected RTX output {width} x {height}, {size} bytes")
    pointer = ctypes.pythonapi.PyCapsule_GetPointer
    pointer.restype = ctypes.c_void_p
    pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    return ctypes.string_at(pointer(buffer, None), size)


class WristCamera:
    def __init__(self, stage, urdf, viewport, headless):
        if not viewport:
            raise RuntimeError("RGB-D needs world.kit and an RTX viewport")
        # Leave the GUI overview independent from the continuously acquired wrist image.
        if not headless:
            from omni.kit.viewport.utility import create_viewport_window
            self.window = create_viewport_window("Engineer RGB-D", width=WIDTH, height=HEIGHT,
                                                 visible=False)
            viewport = self.window.viewport_api
        self.viewport = viewport
        self.initialized = False
        robot = mounted_robot(urdf)
        for name, center, size in BRACKET:
            box(stage, f"{ROOT}/link_4/Bracket_{name}", center, size, (.22, .30, .38))
        mount = origin(robot.find("joint[@name='joint_camera_mount']"))
        optical = origin(robot.find("joint[@name='joint_camera_optical']"))
        root = f"{ROOT}/link_4/camera_link"
        set_transform(UsdGeom.Xform.Define(stage, root), mount)
        housing = UsdGeom.Cube.Define(stage, root + "/Housing")
        housing.CreateSizeAttr(1.)
        size = robot.find("link[@name='camera_link']/visual/geometry/box").get("size")
        housing.AddScaleOp().Set(Gf.Vec3f(*vector(size)))
        housing.CreateDisplayColorAttr([Gf.Vec3f(.115, .155, .20)])
        camera = UsdGeom.Camera.Define(stage, root + "/RGBD")
        # ROS optical +Z forward, +Y down. USD camera -Z forward, +Y up.
        set_transform(camera, optical @ np.diag([1., -1., -1., 1.]))
        camera.CreateHorizontalApertureAttr(WIDTH / 20.)
        camera.CreateVerticalApertureAttr(HEIGHT / 20.)
        camera.CreateFocalLengthAttr(FOCAL / 20.)
        camera.CreateClippingRangeAttr(Gf.Vec2f(NEAR, FAR))
        self.camera = camera.GetPath()
        self.stage = stage

    def capture(self, app, stamp, joints):
        vp = self.viewport
        outputs = {}

        def receiver(name, expected):
            def receive(buffer, size, width, height, fmt):
                if str(fmt).endswith(expected):
                    outputs[name] = read_pixels(buffer, size, width, height)
            return receive

        if not self.initialized:
            vp.updates_enabled = True
            vp.fill_frame = False
            vp.resolution_scale = 1.
            vp.resolution = (WIDTH, HEIGHT)
            vp.camera_path = self.camera
            for _ in range(4):
                app.update()
            product = UsdRender.Product.Get(self.stage, vp.render_product_path)
            var = UsdRender.Var.Define(self.stage, "/Render/Vars/Depth")
            var.CreateSourceNameAttr("Depth")
            product.CreateOrderedVarsRel().AddTarget(var.GetPath())
            for _ in range(16):
                app.update()
            self.initialized = True
        else:
            for _ in range(3):
                app.update()
        capture = vp.schedule_capture(MultiAOVByteCapture(
            ["LdrColor", "Depth"],
            [receiver("rgba", "RGBA8_UNORM"), receiver("z", "D32_SFLOAT")]))
        for _ in range(40):
            app.update()
            if len(outputs) == 2:
                break
        if len(outputs) != 2:
            self.initialized = False
            raise RuntimeError(f"RTX capture incomplete: {list(outputs)}")
        rgba = np.frombuffer(outputs["rgba"], np.uint8).reshape(HEIGHT, WIDTH, 4)
        z = np.frombuffer(outputs["z"], "<f4").reshape(HEIGHT, WIDTH).copy()
        # RTX's reverse-Z depth buffer maps the near plane to 1 and far to 0.
        valid = np.isfinite(z) & (z > 0.) & (z <= 1.)
        z = np.where(valid, NEAR*FAR/(NEAR+z*(FAR-NEAR)), 0.).astype(np.float32)
        data = io.BytesIO()
        np.savez(data, joints=joints, stamp_ns=round(stamp * 1e9), bgr=rgba[:, :, 2::-1], depth_m=z,
                 intrinsics=[FOCAL, FOCAL, (WIDTH-1)/2, (HEIGHT-1)/2])
        return data.getvalue()
