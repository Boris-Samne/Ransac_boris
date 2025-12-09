# LAS file loader module
# processing/las_loader.py
import laspy
import numpy as np

def load_las_laz(path):
    """
    Return Nx3 numpy array of points (x,y,z)
    """
    with laspy.open(path) as fh:
        las = fh.read()
    hx, ox = las.header.scale[0], las.header.offset[0]
    hy, oy = las.header.scale[1], las.header.offset[1]
    hz, oz = las.header.scale[2], las.header.offset[2]
    x = las.X * hx + ox
    y = las.Y * hy + oy
    z = las.Z * hz + oz
    return np.vstack((x,y,z)).T
