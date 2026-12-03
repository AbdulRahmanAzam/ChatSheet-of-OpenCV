"""GLCM (gray-level co-occurrence matrix) texture features: contrast, homogeneity, energy, correlation

Asks: compute glcm texture features contrast homogeneity; gray level co-occurrence matrix code; haralick features
Run: python glcm.py <image>

How it works: quantise to L gray levels; P[i, j] counts how often level i has level j at offset (dx, dy)
(here 1 pixel right), made symmetric and normalised. Features: contrast = sum P (i-j)^2, homogeneity =
sum P / (1 + (i-j)^2), energy = sqrt(sum P^2), correlation = sum (i-mi)(j-mj)P / (si sj).
scikit-image: graycomatrix(gray, [1], [0, np.pi/2], levels=256, symmetric=True, normed=True) + graycoprops.
"""
import sys
import cv2
import numpy as np

LEVELS = 16


def glcm(gray, dx=1, dy=0, levels=LEVELS):
    q = (gray.astype(np.int32) * levels // 256)
    h, w = q.shape
    a = q[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
    b = q[max(0, dy):max(0, dy) + a.shape[0], max(0, dx):max(0, dx) + a.shape[1]]
    P = np.zeros((levels, levels))
    np.add.at(P, (a.ravel(), b.ravel()), 1)
    P = P + P.T
    return P / P.sum()


path = sys.argv[1] if len(sys.argv) > 1 else 'texture.jpg'
gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
if gray is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
P = glcm(gray)
i, j = np.indices(P.shape)
mi, mj = (i * P).sum(), (j * P).sum()
si, sj = np.sqrt(((i - mi) ** 2 * P).sum()), np.sqrt(((j - mj) ** 2 * P).sum())
print(f'contrast    {(P * (i - j) ** 2).sum():.4f}')
print(f'homogeneity {(P / (1 + (i - j) ** 2)).sum():.4f}')
print(f'energy      {np.sqrt((P ** 2).sum()):.4f}')
print(f'correlation {((i - mi) * (j - mj) * P).sum() / (si * sj):.4f}')
