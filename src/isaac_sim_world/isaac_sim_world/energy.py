"""Geometric constraints for upright and side-lying units, in base_link metres."""
import numpy as np
from scipy.optimize import least_squares


def fit_waist(xyz, table_size, base):
    """Fit the 95 mm cap side wall, not the centroid of a partially visible cloud."""
    if len(xyz) < 100 or not np.isfinite(xyz).all():
        raise ValueError("能量单元点云不足")
    top = np.percentile(xyz[:, 2], 99)
    rim = xyz[(xyz[:, 2] > top-.030) & (xyz[:, 2] < top-.009), :2]
    if len(rim) < 80 or abs(top + base[2] - table_size[2] - .150) > .009:
        raise ValueError("顶盖或目标高度与直立能量单元不符")
    # Infer the centre of the partially visible arc, then refine with the CAD radius.
    A = np.column_stack((2*rim, np.ones(len(rim))))
    seed = np.linalg.lstsq(A, np.sum(rim**2, axis=1), rcond=None)[0][:2]
    result = least_squares(lambda xy: np.linalg.norm(rim-xy, axis=1)-.0475,
                           seed, loss='soft_l1', f_scale=.001)
    xy = result.x
    if (not result.success or np.mean(abs(result.fun) < .002) < .7
            or np.any(abs(xy + base[:2]) + .04 > np.array(table_size[:2]) / 2)):
        raise ValueError("能量单元顶盖圆弧拟合不可靠或底座超出桌面")
    middle = xyz[np.abs(xyz[:, 2] - (top-.075)) < .022]
    radii = np.linalg.norm(middle[:, :2]-xy, axis=1)
    if len(middle) < 60 or np.mean((radii > .026) & (radii < .035)) < .65:
        raise ValueError("未找到可夹持的腰部")
    return np.r_[xy, top-.075]


def fit_lying(xyz, table_size, base):
    """Fit both end rings of the side-lying unit, cap toward +Y, using the observed cloud."""
    if len(xyz) < 200 or not np.isfinite(xyz).all():
        raise ValueError('横躺能量单元点云不足')
    lower, upper = np.percentile(xyz[:, 1], [.2, 99.8])
    if not .13 < upper-lower < .17:
        raise ValueError('横躺能量单元长度异常')
    y = (lower+upper)/2
    ends = []
    for offset, radius in ((-.055, .040), (.055, .0475)):
        section = xyz[np.abs(xyz[:, 1]-y-offset) < .006][:, [0, 2]]
        if len(section) < 60:
            raise ValueError('横躺能量单元端部点云不足')
        fit = least_squares(lambda c: np.linalg.norm(section-c, axis=1)-radius,
                            section.mean(axis=0)+[.030, -.010], loss='soft_l1', f_scale=.0005)
        if not fit.success or np.mean(abs(fit.fun) < .002) < .7:
            raise ValueError('横躺能量单元端部拟合失败')
        ends.append(np.array([fit.x[0], y+offset, fit.x[1]]))
    axis = ends[1]-ends[0]
    axis /= np.linalg.norm(axis)
    center = np.mean(ends, axis=0)
    center += axis * np.mean(np.percentile((xyz-center) @ axis, [.1, 99.9]))
    world = center + base
    if (axis[1] < .98 or abs(world[2]-table_size[2]-.044) > .008 or
            np.any(abs(world[:2])+[.0475, .075] > np.asarray(table_size[:2])/2)):
        raise ValueError('横躺目标未稳定位于桌面')
    # Use a downward approach, perpendicular to the measured axis of the two unequal ends.
    lateral = np.cross(axis, [0., 0., -1.])
    lateral /= np.linalg.norm(lateral)
    return center, np.column_stack((np.cross(lateral, axis), lateral, axis))


def side_goals(poses, center, fingertip, jaw_depth, frame=None):
    """Constrain scored GraspGenX proposals in the unit's local frame."""
    seen = []
    basis = np.eye(3) if frame is None else frame
    for rank, pose in enumerate(poses, 1):
        local = basis.T @ pose[:3, :3]
        axis = local[:, 2]
        if (abs(axis[2]) > .4 or abs(local[2, 0]) > .4
                or np.linalg.norm(pose[:3, 3]-center) > .075):
            continue
        # Fold equivalent grasps about the unit axis into the approach sector.
        yaw = (np.arctan2(axis[1], axis[0]) + np.pi/4) % (np.pi/2) - np.pi/4
        if frame is not None:
            yaw = np.clip(yaw, -.08, .08)
        if abs(yaw) > .20 or any(abs(yaw-prev) < .02 for prev in seen):
            continue
        seen.append(yaw)
        c, s = np.cos(yaw), np.sin(yaw)
        goal = np.eye(4)
        goal[:3, :3] = basis @ [[s, 0, c], [-c, 0, s], [0, -1, 0]]
        # cuRobo uses the wizard TCP, while the physical contact is farther forward.
        goal[:3, 3] = center - (jaw_depth-fingertip)*goal[:3, 2]
        yield rank, goal
