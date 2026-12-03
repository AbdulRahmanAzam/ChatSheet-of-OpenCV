"""Histogram of edge directions (HED) and histogram of intensity gradients (HIG)

Asks: histogram of edge directions of an image; edge direction histogram feature; histogram of intensity gradients; gradient magnitude histogram
Run: python edge_direction_hist.py <image> [bins]

How it works: Sobel gives gx, gy per pixel; direction = atan2(gy, gx) in 0..180 degrees, magnitude =
sqrt(gx^2 + gy^2). HED: histogram of the directions of edge pixels only (Canny mask), each weighted by its
magnitude, normalised to sum 1; it describes shape. HIG: histogram of the gradient magnitudes, which
describes how strong the edges/texture are. Unlike HOG there are no cells or blocks: one global histogram.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
bins = int(sys.argv[2]) if len(sys.argv) > 2 else 18
gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
if gray is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
blur = cv2.GaussianBlur(gray, (3, 3), 0)
gx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
gy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
mag = np.sqrt(gx ** 2 + gy ** 2)
ang = np.degrees(np.arctan2(gy, gx)) % 180
edges = cv2.Canny(blur, 50, 150) > 0
hed, be = np.histogram(ang[edges], bins=bins, range=(0, 180), weights=mag[edges])
hed = hed / max(hed.sum(), 1e-9)
hig, bm = np.histogram(mag, bins=bins, range=(0, mag.max() + 1e-9))
hig = hig / hig.sum()
print(f'edge pixels {int(edges.sum())}; dominant edge direction {be[hed.argmax()]:.0f}-{be[hed.argmax() + 1]:.0f} deg')
print('HED:', np.round(hed, 3).tolist())
print('HIG:', np.round(hig, 3).tolist())
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
axes[0].imshow(edges, cmap='gray'); axes[0].set_title('Canny edge pixels'); axes[0].axis('off')
axes[1].bar(be[:-1], hed, width=180 / bins, align='edge'); axes[1].set_title('Histogram of edge directions (deg)')
axes[2].bar(bm[:-1], hig, width=bm[1] - bm[0], align='edge'); axes[2].set_title('Histogram of gradient magnitudes')
plt.tight_layout(); plt.savefig('edge_direction_hist.png', dpi=100, bbox_inches='tight'); plt.show()
