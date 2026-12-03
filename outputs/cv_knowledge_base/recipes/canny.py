"""Canny edge detection (with automatic thresholds from the median)

Asks: detect edges with canny; canny edge detector code; cv2.Canny thresholds
Run: python canny.py <image> [low high]

How it works: blur (noise makes false edges) -> Sobel gradients -> non-maximum suppression (thin edges to
1 pixel) -> double threshold: above `high` = strong edge, below `low` = dropped, in between kept only when
connected to a strong edge (hysteresis). Usual ratio high = 2-3 x low. Without thresholds the script uses
low = 0.66 x median, high = 1.33 x median of the blurred image.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
if gray is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
blur = cv2.GaussianBlur(gray, (5, 5), 1.4)
if len(sys.argv) > 3:
    low, high = int(sys.argv[2]), int(sys.argv[3])
else:
    m = np.median(blur)
    low, high = int(max(0, 0.66 * m)), int(min(255, 1.33 * m))
edges = cv2.Canny(blur, low, high)
print(f'thresholds low={low}, high={high}; edge pixels: {np.count_nonzero(edges)} ({100 * np.mean(edges > 0):.1f}%)')
cv2.imwrite('edges.png', edges)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].imshow(gray, cmap='gray'); axes[0].set_title('Original')
axes[1].imshow(edges, cmap='gray'); axes[1].set_title(f'Canny ({low}, {high})')
for ax in axes:
    ax.axis('off')
plt.tight_layout(); plt.savefig('canny.png', dpi=100, bbox_inches='tight'); plt.show()
