# Color utilities module
# utils/colors.py
import numpy as np

def hsv_to_rgb(h, s, v):
    i = int(h*6)
    f = h*6 - i
    p = v*(1-s)
    q = v*(1-f*s)
    t = v*(1-(1-f)*s)
    i = i % 6
    if i == 0: r,g,b = v,t,p
    elif i == 1: r,g,b = q,v,p
    elif i == 2: r,g,b = p,v,t
    elif i == 3: r,g,b = p,q,v
    elif i == 4: r,g,b = t,p,v
    else: r,g,b = v,p,q
    return np.array([r,g,b])

def generate_distinct_colors(n):
    if n <= 0:
        return np.zeros((0,3))
    colors = []
    for i in range(n):
        h = (i * 0.618033988749895) % 1.0
        colors.append(hsv_to_rgb(h, 0.7, 0.9))
    return np.array(colors)
