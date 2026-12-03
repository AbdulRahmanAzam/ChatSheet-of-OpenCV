"""Lab 07 Q1(d): Affine Transformation - do straight lines stay straight?

Run: python L07_Q1d.py <image>

Approach:
1. Draw a grid of straight lines (horizontal, vertical and two diagonals) on the image so the effect is
   visible.
2. Affine matrix from 3 point pairs: cv2.getAffineTransform(src_tri, dst_tri) with the triangle corners
   taken as fractions of the image size (the destination squeezes, slants and moves the triangle).
3. cv2.warpAffine applies it.
4. Measure: sample many points on each grid line, transform them with the matrix, fit a straight line
   and print the largest distance from it (straightness), and the angle between two originally parallel
   lines before/after (parallelism).

Answers:
- Yes, straight lines remain straight: an affine map is linear plus a translation,
  p' = A p + t, so a line p(s) = p0 + s d becomes p0' + s (A d), again a line. Parallel lines stay
  parallel (same direction A d) and ratios of lengths along a line are kept (a midpoint stays a midpoint).
- What changes: angles, lengths and areas (squares become parallelograms). Only a projective transform
  can make parallel lines meet.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
h, w = img.shape[:2]
grid = img.copy()
lines = []
for f in (0.25, 0.5, 0.75):
    lines += [((0, f * h), (w - 1, f * h)), ((f * w, 0), (f * w, h - 1))]
lines += [((0, 0), (w - 1, h - 1)), ((0, h - 1), (w - 1, 0))]
for (x1, y1), (x2, y2) in lines:
    cv2.line(grid, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)

src = np.float32([[0, 0], [w - 1, 0], [0, h - 1]])
dst = np.float32([[0.1 * w, 0.2 * h], [0.85 * w, 0.05 * h], [0.25 * w, 0.9 * h]])
M = cv2.getAffineTransform(src, dst)
out = cv2.warpAffine(grid, M, (w, h))
np.set_printoptions(precision=4, suppress=True)
print('Affine matrix (2x3):\n', M)

print(f'{"line":<6}{"max distance from a straight line (px)":>40}')
dirs = []
for i, (a, b) in enumerate(lines, 1):
    s = np.linspace(0, 1, 200)[:, None]
    pts = np.array(a) + s * (np.array(b) - np.array(a))
    q = pts @ M[:, :2].T + M[:, 2]
    d = q[-1] - q[0]
    nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    dev = np.abs((q - q[0]) @ nrm).max()
    dirs.append(d / np.linalg.norm(d))
    print(f'{i:<6}{dev:>40.2e}')
ang_before = 0.0
ang_after = np.degrees(np.arccos(np.clip(abs(dirs[0] @ dirs[2]), -1, 1)))
print(f'Lines 1 and 3 (both horizontal): angle {ang_before:.1f} deg before, {ang_after:.4f} deg after -> still parallel')
v0 = np.array([1.0, 0]); v1 = np.array([0, 1.0])
a0, a1 = M[:, :2] @ v0, M[:, :2] @ v1
print(f'Right angle between horizontal and vertical lines becomes '
      f'{np.degrees(np.arccos(a0 @ a1 / np.linalg.norm(a0) / np.linalg.norm(a1))):.1f} deg (angles change)')

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
axes[0].imshow(cv2.cvtColor(grid, cv2.COLOR_BGR2RGB)); axes[0].set_title('Original with straight lines')
axes[0].scatter(src[:, 0], src[:, 1], c='r', s=60)
axes[1].imshow(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)); axes[1].set_title('Affine: lines stay straight and parallel')
axes[1].scatter(dst[:, 0], dst[:, 1], c='r', s=60)
for ax in axes:
    ax.axis('off')
plt.tight_layout()
plt.savefig('L07-Q1d_result.png', dpi=110, bbox_inches='tight')
plt.show()
