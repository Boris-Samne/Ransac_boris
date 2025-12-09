# RANSAC line detection module
# processing/ransac_line.py
import numpy as np

def ransac_line_2d(points2d, threshold=0.02, max_iterations=500):
    n = points2d.shape[0]
    if n < 2:
        return None, None, 0
    best_count = 0
    best_model = None
    best_mask = None
    rng = np.random.default_rng()
    for _ in range(int(max_iterations)):
        i,j = rng.choice(n, size=2, replace=False)
        p1 = points2d[i]; p2 = points2d[j]
        d = p2 - p1
        nd = np.linalg.norm(d)
        if nd == 0:
            continue
        d = d / nd
        diffs = points2d - p1
        proj = np.dot(diffs, d)
        closest = p1 + np.outer(proj, d)
        dist = np.linalg.norm(points2d - closest, axis=1)
        mask = dist <= threshold
        cnt = int(mask.sum())
        if cnt > best_count:
            best_count = cnt
            best_model = (p1.copy(), d.copy())
            best_mask = mask.copy()
    return best_model, best_mask, best_count

def detect_lines_2d(points2d, threshold=0.02, min_inliers=30, max_iterations=500, max_lines=10):
    remaining = points2d.copy()
    remaining_idx = np.arange(points2d.shape[0])
    lines = []
    while True:
        if remaining.shape[0] < 2:
            break
        model, mask, count = ransac_line_2d(remaining, threshold=threshold, max_iterations=max_iterations)
        if model is None or count < min_inliers:
            break
        p0, d = model
        global_idx = remaining_idx[mask]
        lines.append({'p0': p0.copy(), 'd': d.copy(), 'indices': global_idx, 'count': int(count)})
        remaining = remaining[~mask]
        remaining_idx = remaining_idx[~mask]
        if len(lines) >= max_lines:
            break
    return lines

def line_segment_from_inliers_2d(points2d, p0, d):
    diffs = points2d - p0
    t = diffs @ d
    p_start = p0 + t.min()*d
    p_end = p0 + t.max()*d
    return p_start, p_end
