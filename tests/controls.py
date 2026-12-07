"""Analytic controls whose geometric images agree but whose gluing differs."""
import numpy as np

from surface.model import build_mesh


def sleeves(layers=((38, False), (38, True), (32, False)), n=16, rows=6):
    positions, polygons = [], []
    for radius, opened in layers:
        stride = n+int(opened)
        start = len(positions)
        angle = 2*np.pi*(np.arange(stride) % n)/n
        for j in range(rows+1):
            z = 60*j/rows
            positions.extend(np.column_stack((radius*np.cos(angle)+7*np.sin(np.pi*j/rows),
                                             0.82*radius*np.sin(angle), np.full(stride, z))))
        for j in range(rows):
            for i in range(n):
                a = start+j*stride+i
                b = start+j*stride+(i+1 if opened else (i+1)%n)
                polygons.append((a, b, b+stride, a+stride))
    return build_mesh(positions, np.arange(0, 4*len(polygons)+1, 4, dtype=np.uint32),
                      np.asarray(polygons).ravel(), unit="mm")
