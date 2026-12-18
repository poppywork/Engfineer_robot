"""Calibrated RGB-D projection. Z is in metres in the color optical frame."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Calibration:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: tuple = (0., 0., 0., 0., 0.)

    def __post_init__(self):
        values = (self.fx, self.fy, self.cx, self.cy, *self.distortion)
        if (not np.isfinite(values).all() or min(self.fx, self.fy, self.width, self.height) <= 0
                or len(self.distortion) not in (5, 8)):
            raise ValueError('无效的相机内参或畸变参数')

    @property
    def matrix(self):
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], np.float64)

    def rays(self):
        v, u = np.indices((self.height, self.width), dtype=np.float32)
        pixels = np.stack((u, v), axis=-1)
        if any(self.distortion):
            return cv2.undistortPoints(pixels.reshape(-1, 1, 2), self.matrix,
                                       np.array(self.distortion, float)).reshape(pixels.shape)
        return (pixels - np.float32([self.cx, self.cy])) / np.float32([self.fx, self.fy])


@dataclass
class Cloud:
    xyz: np.ndarray
    rgb: np.ndarray

    def packed(self):
        # PCL's rgb is a float field carrying the bits 0x00RRGGBB.
        data = np.empty((len(self.xyz), 4), dtype='<f4')
        data[:, :3] = self.xyz
        r, g, b = self.rgb.astype(np.uint32).T
        data.view('<u4')[:, 3] = (r << 16) | (g << 8) | b
        return data

    def save(self, path):
        vertices = np.empty(len(self.xyz), dtype=[('xyz', '<f4', 3), ('rgb', 'u1', 3)])
        vertices['xyz'], vertices['rgb'] = self.xyz, self.rgb
        with path.open('wb') as stream:
            stream.write(('ply\nformat binary_little_endian 1.0\n'
                          f'element vertex {len(vertices)}\n'
                          'property float x\nproperty float y\nproperty float z\n'
                          'property uchar red\nproperty uchar green\nproperty uchar blue\n'
                          'end_header\n').encode('ascii'))
            vertices.tofile(stream)


# Mirrors realman_zx_x86_ws cloud_processing.yaml, separate from legacy SOR.
FILTER_DEFAULTS = dict(clean_target=True, filter_neighbors=20, outlier_sigma=6.,
                       minimum_threshold_m=.010, local_depth_gap_m=.005,
                       cluster_radius_m=.008, cluster_min_points=10,
                       cluster_max_distance_m=.08, max_object_points=30000,
                       min_object_points=50)


def project(bgr, mask, depth, rays, cfg, *, report=None):
    h, w = mask.shape
    if bgr.shape != (h, w, 3) or depth.shape != (h, w) or rays.shape != (h, w, 2):
        raise ValueError('彩色图、掩码、对齐深度和内参尺寸不一致')
    radius = cfg['erode_px']
    if radius:
        size = 2 * radius + 1
        mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    keep = ((mask > 0) & np.isfinite(depth) & (depth > 0)
            & (depth >= cfg['min_depth_m']) & (depth <= cfg['max_depth_m']))
    from .object_cloud_filter import ObjectCloudFilterConfig, filter_object_points, limit_object_points
    v, u = np.nonzero(keep)
    z = depth[v, u]
    xyz_map = np.zeros((h, w, 3), np.float32)
    xyz_map[v, u, :2] = rays[v, u] * z[:, None]
    xyz_map[v, u, 2] = z
    keep &= np.isfinite(xyz_map).all(axis=2)
    stats = dict(input_points=int(keep.sum()))
    # Callers passing pre-migration configs retain their original settings.
    if cfg.get('clean_target', False):
        params = FILTER_DEFAULTS | cfg
        spec = ObjectCloudFilterConfig(
            outlier_neighbors=params['filter_neighbors'], outlier_sigma=params['outlier_sigma'],
            minimum_threshold_m=params['minimum_threshold_m'], local_depth_gap_m=params['local_depth_gap_m'],
            cluster_radius_m=params['cluster_radius_m'], cluster_min_points=params['cluster_min_points'],
            cluster_max_distance_m=params['cluster_max_distance_m'])
        keep, _, stats = filter_object_points(depth, keep, xyz_map, spec)
        minimum, maximum = params['min_object_points'], params['max_object_points']
        if minimum < 0 or maximum < 0 or (maximum and maximum < minimum):
            raise ValueError('目标点数上下限不合法')
        selected = limit_object_points(np.flatnonzero(keep), maximum)
        keep.fill(False)
        if len(selected) >= minimum:
            keep.flat[selected] = True
    # Keep pixel and color association through every optional selection.
    ids = np.flatnonzero(keep)
    xyz = xyz_map.reshape(-1, 3)
    if cfg['voxel_m'] and len(ids):
        voxels = np.floor(xyz[ids] / cfg['voxel_m']).astype(np.int64)
        ids = ids[np.unique(voxels, axis=0, return_index=True)[1]]
    k = cfg['outlier_neighbors']
    if k and len(ids) > k:
        from scipy.spatial import cKDTree
        points = xyz[ids]
        distances = cKDTree(points).query(points, k=k+1, workers=2)[0][:, 1:].mean(axis=1)
        ids = ids[distances <= distances.mean() + cfg['outlier_std'] * distances.std()]
    if cfg.get('clean_target', False) and len(ids) < minimum:
        ids = ids[:0]
    masked = np.zeros_like(depth, dtype=np.float32)
    masked.flat[ids] = xyz[ids, 2]
    if report is not None:
        report.update(stats, output_points=len(ids))
    return masked, Cloud(xyz[ids], bgr.reshape(-1, 3)[ids, ::-1].copy())
