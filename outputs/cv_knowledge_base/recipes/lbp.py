"""Local Binary Pattern (LBP) image and histogram with NumPy

Asks: compute local binary pattern histogram; lbp code numpy; lbp texture descriptor
Run: python lbp.py <image>

How it works: each pixel compares its 8 neighbours with itself (neighbour >= centre -> 1) and reads the
8 bits clockwise as a number 0-255; the histogram of these codes describes the texture and does not change
with brightness shifts. scikit-image version: skimage.feature.local_binary_pattern(gray, P=8, R=1,
method='uniform') (uniform: 10 bins, rotation-invariant).
"""
import sys
import cv2
import numpy as np


def lbp(gray):
    g = gray.astype(np.int16)
    c = g[1:-1, 1:-1]
    code = np.zeros_like(c, dtype=np.uint8)
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]       # clockwise from top-left
    for bit, (dy, dx) in enumerate(offsets):
        neighbour = g[1 + dy:g.shape[0] - 1 + dy, 1 + dx:g.shape[1] - 1 + dx]
        code |= ((neighbour >= c).astype(np.uint8) << (7 - bit))
    return code


path = sys.argv[1] if len(sys.argv) > 1 else 'texture.jpg'
gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
if gray is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
codes = lbp(gray)
hist = np.bincount(codes.ravel(), minlength=256).astype(float)
hist /= hist.sum()
print(f'LBP image {codes.shape}, 256-bin normalised histogram; 5 most common codes: {np.argsort(-hist)[:5].tolist()}')
cv2.imwrite('lbp.png', codes)
