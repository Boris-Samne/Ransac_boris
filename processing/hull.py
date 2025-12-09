# Convex hull module
# processing/hull.py
import numpy as np

def convex_hull_2d(points):
    pts = np.array(points)
    if pts.shape[0] <= 1:
        return pts.copy()
    order = np.lexsort((pts[:,1], pts[:,0]))
    pts = pts[order]
    def cross(o,a,b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    lower=[]
    for p in pts:
        while len(lower)>=2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(tuple(p))
    upper=[]
    for p in pts[::-1]:
        while len(upper)>=2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(tuple(p))
    hull = lower[:-1] + upper[:-1]
    return np.array(hull)
