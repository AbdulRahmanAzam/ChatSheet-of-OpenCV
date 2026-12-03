"""Laplacian of Gaussian (LoG) edge detection with zero crossings

Asks: laplacian of gaussian edge detection; LoG edge detector; zero crossings of the laplacian; marr hildreth edges
Run: python log_edges.py <image> [sigma]

How it works: smooth with a Gaussian first (the Laplacian alone amplifies noise), then take the Laplacian
(second derivative, cv2.Laplacian). Edges are where the LoG response changes sign (zero crossings) with a
large enough jump; a bigger sigma keeps only coarse edges. This is the Marr-Hildreth edge detector.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
sigma = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
if gray is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
blur = cv2.GaussianBlur(gray.astype(np.float64), (0, 0), sigma)
log = cv2.Laplacian(blur, cv2.CV_64F, ksize=3)
# zero crossing: sign change to the right or below, with a jump above 5% of the max response
thr = 0.05 * np.abs(log).max()
zc = np.zeros(gray.shape, np.uint8)
for a, b in ((log[:, :-1], log[:, 1:]), (log[:-1, :], log[1:, :])):
    m = (np.sign(a) != np.sign(b)) & (np.abs(a - b) > thr)
    zc[:m.shape[0], :m.shape[1]][m] = 255
print(f'sigma {sigma}: LoG range {log.min():.1f}..{log.max():.1f}, edge pixels {int((zc > 0).sum())}')
cv2.imwrite('log_edges.png', zc)
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, im, t in zip(axes, (gray, log, zc), ('Original', f'LoG response (sigma={sigma})', 'Zero crossings = edges')):
    ax.imshow(im, cmap='gray'); ax.set_title(t); ax.axis('off')
plt.tight_layout(); plt.savefig('log.png', dpi=100, bbox_inches='tight'); plt.show()
