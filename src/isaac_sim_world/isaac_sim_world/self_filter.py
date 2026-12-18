"""Camera-space rejection using the joint feedback captured at the same PhysX step."""
import numpy as np
import yaml

from .model import Model, origin
from .mount import mounted_robot


class SelfFilter:
    def __init__(self, description):
        self.model = Model(description/'urdf/engineer_camera.urdf')
        root = mounted_robot(self.model.path)
        self.mount = origin(root.find("joint[@name='joint_camera_mount']"))
        self.optical = origin(root.find("joint[@name='joint_camera_optical']"))
        path = description/'config/engineer_camera_96.yml'
        data = yaml.safe_load(path.read_text())['collision_spheres']
        self.groups = {link: np.array([[*s['center'], s['radius']] for s in group])
                       for link, group in data.items()}

    def spheres(self, joints):
        if np.shape(joints) != (8,) or not np.isfinite(joints).all():
            raise ValueError('深度帧缺少同步关节数据')
        frames = self.model.frames(joints[:6], joints[6])
        frames['camera_link'] = frames['link_4'] @ self.mount
        optical = np.linalg.inv(frames['camera_link'] @ self.optical)
        groups = []
        for name, local in self.groups.items():
            t = optical @ frames[name]
            centers = local[:, :3] @ t[:3, :3].T + t[:3, 3]
            groups.append(np.column_stack([centers, local[:, 3]+.010]))
        return np.vstack(groups)


def remove_robot(depth, cal, spheres):
    """Project a conservative box, then test the true 3-D radius only in that box."""
    z = depth.copy()
    x = (np.arange(cal.width, dtype=np.float32)-cal.cx)/cal.fx
    y = (np.arange(cal.height, dtype=np.float32)-cal.cy)/cal.fy
    for a, b, c, r in spheres:
        if c+r <= 0:
            continue
        near, far = max(.0001, c-r), c+r
        u0 = x.searchsorted((a-r)/(near if a<r else far))
        u1 = x.searchsorted((a+r)/(far if a < -r else near), 'right')
        v0 = y.searchsorted((b-r)/(near if b<r else far))
        v1 = y.searchsorted((b+r)/(far if b < -r else near), 'right')
        part = z[v0:v1, u0:u1]
        if not part.size or part.max() < near or part.min() > far:
            continue
        d2 = (part-c)**2 + (part*x[u0:u1]-a)**2 + (part*y[v0:v1, None]-b)**2
        part[d2 <= r*r] = 0.
    return z
