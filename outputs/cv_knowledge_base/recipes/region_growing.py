"""Region growing segmentation from a seed point

Asks: segment a region with region growing from a seed point; seeded region growing; grow a region from a seed pixel; cv2.floodFill segmentation
Run: python region_growing.py <image> [x y] [tolerance]      (default seed: image centre, tolerance 12)

How it works: start from a seed pixel, keep adding 4-connected neighbours whose intensity is within
`tolerance` of the region's running mean, until no neighbour qualifies (breadth-first search). cv2.floodFill
with loDiff/upDiff and FLOODFILL_FIXED_RANGE is the built-in version (compares with the seed value instead).
"""
import sys
from collections import deque
import cv2
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float64)
h, w = gray.shape
sx, sy = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (w // 2, h // 2)
tol = float(sys.argv[4]) if len(sys.argv) > 4 else 12.0
region = np.zeros((h, w), bool)
region[sy, sx] = True
q = deque([(sy, sx)])
total, count = gray[sy, sx], 1
while q:
    y, x = q.popleft()
    for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
        if 0 <= ny < h and 0 <= nx < w and not region[ny, nx] and abs(gray[ny, nx] - total / count) <= tol:
            region[ny, nx] = True
            total += gray[ny, nx]; count += 1
            q.append((ny, nx))
mask = np.zeros((h + 2, w + 2), np.uint8)              # built-in comparison: cv2.floodFill
cv2.floodFill(gray.astype(np.uint8).copy(), mask, (sx, sy), 255, tol, tol,
              4 | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (255 << 8))
print(f'seed ({sx}, {sy}) value {gray[sy, sx]:.0f}, tolerance {tol}: region {count} px '
      f'({100 * count / (h * w):.1f}% of image), mean {total / count:.1f}; cv2.floodFill region {int((mask[1:-1, 1:-1] > 0).sum())} px')
out = img.copy()
out[region] = (0.5 * out[region] + (0, 0, 127)).astype(np.uint8)
cv2.circle(out, (sx, sy), 4, (0, 255, 0), -1)
cv2.imwrite('region_growing.jpg', out)
