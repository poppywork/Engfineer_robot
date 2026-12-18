"""Conservative organized target filtering, independent of ROS and models.

Port of FoundationStereo/rviz_viewer/outlier_filter.py's conservative algorithm.
Use calibrated XYZ on the ORIGINAL depth grid, not a resampled/projected RGB grid:
this preserves pixel adjacency and supports distortion-aware depth backprojection.
Background obstacles must never be passed through target component filtering.
"""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class ObjectCloudFilterConfig:
    outlier_neighbors: int = 20
    outlier_sigma: float = 10.0
    local_depth_gap_m: float = 0.01
    minimum_threshold_m: float = 0.006
    cluster_radius_m: float = 0.006
    cluster_min_points: int = 15
    cluster_max_distance_m: float = 0.03

    def __post_init__(self):
        for name, minimum in (("outlier_neighbors", 2), ("cluster_min_points", 0)):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        for name in ("outlier_sigma", "local_depth_gap_m", "minimum_threshold_m",
                     "cluster_radius_m", "cluster_max_distance_m"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.outlier_sigma == 0 or self.cluster_radius_m == 0:
            raise ValueError("outlier_sigma and cluster_radius_m must be positive")


def limit_object_points(points, maximum):
    """Deterministic cap AFTER filtering; zero/negative disables only the cap."""
    points = np.asarray(points)
    if maximum > 0 and len(points) > maximum:
        selected = np.random.default_rng(0).choice(len(points), maximum, replace=False)
        return points[selected]
    return points


def filter_object_points(depth, target_mask, xyz_map, config=ObjectCloudFilterConfig()):
    """Return original-grid keep/removed masks and additive removal statistics.

    XYZ is in the depth camera frame. Component tests all use the original dense
    target points, then union their removals with the statistical+2D decision.
    No mutation, point averaging, pre-cap, fallback algorithm or voxel processing.
    """
    depth = np.asarray(depth)
    target_mask = np.asarray(target_mask, dtype=bool)
    xyz_map = np.asarray(xyz_map)
    if depth.ndim != 2 or target_mask.shape != depth.shape or xyz_map.shape != (*depth.shape, 3):
        raise ValueError("depth, target mask and organized XYZ dimensions differ")
    valid = target_mask & np.isfinite(depth) & (depth > 0) & np.isfinite(xyz_map).all(axis=2)
    y, x = np.nonzero(valid)
    points = xyz_map[y, x]
    report = dict(input_points=len(points), statistical_removed_points=0,
                  cluster_added_points=0, distant_cluster_added_points=0,
                  removed_points=0, kept_points=len(points), threshold_m=None,
                  **vars(config))
    if len(points) <= config.outlier_neighbors:
        report["skipped_reason"] = "insufficient_neighbors"
        return valid, np.zeros_like(valid), report

    distances, indices = cKDTree(points).query(points, k=config.outlier_neighbors + 1, workers=4)
    mean_distance = distances[:, 1:].mean(axis=1)
    median = float(np.median(mean_distance))
    mad = float(1.4826 * np.median(np.abs(mean_distance - median)))
    cutoff = max(median + config.outlier_sigma * mad, config.minimum_threshold_m)
    outliers = mean_distance > cutoff

    support = np.zeros(depth.shape, dtype=np.uint8)
    height, width = depth.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if not (dx or dy):
                continue
            y1, y2 = max(0, dy), min(height, height + dy)
            x1, x2 = max(0, dx), min(width, width + dx)
            dst = (slice(y1, y2), slice(x1, x2))
            src = (slice(y1-dy, y2-dy), slice(x1-dx, x2-dx))
            with np.errstate(invalid="ignore"):
                continuous = np.abs(depth[dst] - depth[src]) <= config.local_depth_gap_m
            support[dst] += valid[src] & valid[dst] & continuous
    outliers &= support[y, x] <= 1
    report["statistical_removed_points"] = int(outliers.sum())

    if config.cluster_min_points > 1:
        edges = distances[:, 1:] <= config.cluster_radius_m
        rows = np.broadcast_to(np.arange(len(points))[:, None], indices[:, 1:].shape)
        graph = coo_matrix((np.ones(int(edges.sum()), dtype=np.uint8),
                            (rows[edges], indices[:, 1:][edges])),
                           shape=(len(points), len(points)))
        _, labels = connected_components(graph, directed=False)
        sizes = np.bincount(labels)
        small = sizes[labels] < config.cluster_min_points
        report["cluster_added_points"] = int(np.count_nonzero(small & ~outliers))
        outliers |= small
        if config.cluster_max_distance_m > 0:
            main = int(np.argmax(sizes))
            other = np.flatnonzero(labels != main)
            if len(other):
                to_main = cKDTree(points[labels == main]).query(points[other], workers=4)[0]
                order = np.argsort(labels[other], kind="stable")
                sorted_indices, sorted_distances = other[order], to_main[order]
                _, starts, counts = np.unique(labels[sorted_indices], return_index=True, return_counts=True)
                distant = np.zeros(len(points), dtype=bool)
                for start, count in zip(starts, counts):
                    end = start + count
                    if np.median(sorted_distances[start:end]) > config.cluster_max_distance_m:
                        distant[sorted_indices[start:end]] = True
                report["distant_cluster_added_points"] = int(np.count_nonzero(distant & ~outliers))
                outliers |= distant

    removed = np.zeros_like(valid)
    removed[y[outliers], x[outliers]] = True
    keep = valid & ~removed
    report.update(removed_points=int(removed.sum()), kept_points=int(keep.sum()),
                  threshold_m=cutoff, median_neighbor_distance_m=median, scaled_mad_m=mad)
    return keep, removed, report
