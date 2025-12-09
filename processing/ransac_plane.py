# RANSAC plane detection module
# processing/ransac_plane.py
import numpy as np
import open3d as o3d

def plane_from_points(p1, p2, p3):
    v1 = p2 - p1
    v2 = p3 - p1
    n = np.cross(v1, v2)
    norm = np.linalg.norm(n)
    if norm == 0:
        return None
    n = n / norm
    a,b,c = n
    d = -np.dot(n, p1)
    return (a,b,c,d)

def distances_to_plane(points, plane):
    a,b,c,d = plane
    return np.abs(points @ np.array([a,b,c]) + d)

def ransac_plane_py(points, threshold=0.02, max_iterations=1000):
    """
    Pure Python RANSAC (fallback). Returns plane tuple and mask of inliers.
    """
    n = points.shape[0]
    if n < 3:
        return None, None, 0
    best_count = 0
    best_plane = None
    best_mask = None
    rng = np.random.default_rng()
    for _ in range(int(max_iterations)):
        idx = rng.choice(n, size=3, replace=False)
        plane = plane_from_points(points[idx[0]], points[idx[1]], points[idx[2]])
        if plane is None:
            continue
        dist = distances_to_plane(points, plane)
        mask = dist <= threshold
        cnt = int(mask.sum())
        if cnt > best_count:
            best_count = cnt
            best_plane = plane
            best_mask = mask.copy()
    return best_plane, best_mask, best_count

def detect_planes(points, threshold=0.02, min_inliers=500, max_iterations=1000, max_planes=5, use_open3d=True):
    """
    Detect planes iteratively. Prefer Open3D segment_plane for speed if available.
    Returns list of dicts: {'plane':(a,b,c,d), 'indices': np.array}
    """
    remaining_idx = np.arange(points.shape[0])
    remaining = points.copy()
    planes = []
    # Try Open3D built-in (C++) for speed
    if use_open3d:
        try:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(remaining)
            for _ in range(max_planes):
                model, inliers = pcd.segment_plane(distance_threshold=threshold, ransac_n=3, num_iterations=max_iterations)
                if len(inliers) < min_inliers:
                    break
                # model is [a,b,c,d] with normal length 1
                mask = np.zeros(remaining.shape[0], dtype=bool)
                mask[inliers] = True
                inlier_idx = remaining_idx[mask]
                planes.append({'plane': tuple(model), 'indices': inlier_idx, 'count': int(len(inliers))})
                # remove inliers
                remaining = remaining[~mask]
                remaining_idx = remaining_idx[~mask]
                if remaining.shape[0] < 3:
                    break
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(remaining)
            return planes
        except Exception:
            # fallback to pure python
            pass
    # pure python fallback
    while True:
        if remaining.shape[0] < 3:
            break
        plane, mask, count = ransac_plane_py(remaining, threshold=threshold, max_iterations=max_iterations)
        if plane is None or count < min_inliers:
            break
        inlier_idx = remaining_idx[mask]
        planes.append({'plane': plane, 'indices': inlier_idx, 'count': int(count)})
        remaining = remaining[~mask]
        remaining_idx = remaining_idx[~mask]
        if len(planes) >= max_planes:
            break
    return planes
