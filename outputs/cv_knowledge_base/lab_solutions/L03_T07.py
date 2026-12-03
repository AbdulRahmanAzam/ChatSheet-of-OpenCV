"""Lab 03 Task 7: The Glitched Image (General Affine Transformation)

Run: python L03_T07.py <photo>

Approach:
1. Simulate the glitch with a general affine matrix (squish + slant + rotate + move all at once) and
   record three landmarks: their start positions (in the glitched photo) and their true end positions.
2. An affine map has 6 unknowns: x' = a x + b y + c,  y' = d x + e y + f. Each point pair gives 2 equations,
   so 3 non-collinear pairs give a 6x6 linear system A p = b:
       [x y 1 0 0 0] [a]   [x']
       [0 0 0 x y 1] [b] = [y']   (one pair of rows per landmark)
3. Solve with np.linalg.solve, build [[a b c], [d e f], [0 0 1]] and warp the glitched photo back.
4. Check against cv2.getAffineTransform (same 3 points) and against the original photo.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt


def solve_affine(src, dst):
    A, b = np.zeros((6, 6)), np.zeros(6)
    for i, ((x, y), (u, v)) in enumerate(zip(src, dst)):
        A[2 * i] = [x, y, 1, 0, 0, 0]
        A[2 * i + 1] = [0, 0, 0, x, y, 1]
        b[2 * i], b[2 * i + 1] = u, v
    if abs(np.linalg.det(A)) < 1e-9:
        raise ValueError('The three landmarks are collinear: choose points that form a triangle')
    p = np.linalg.solve(A, b)
    return A, b, np.array([[p[0], p[1], p[2]], [p[3], p[4], p[5]], [0, 0, 1]])


path = sys.argv[1] if len(sys.argv) > 1 else 'photo.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
h, w = img.shape[:2]

# The glitch: squish x 0.8, slant 0.25, rotate 12 deg, move (40, 25)
t = np.deg2rad(12)
glitch = (np.array([[1, 0, 40], [0, 1, 25], [0, 0, 1]]) @ np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
          @ np.array([[1, 0.25, 0], [0, 1, 0], [0, 0, 1]]) @ np.diag([0.8, 1.0, 1.0]))
glitched = cv2.warpAffine(img, glitch[:2], (w, h))

# Three landmarks (corners of a triangle in the true photo) and where the glitch moved them
true_pts = np.array([[0.2 * w, 0.2 * h], [0.8 * w, 0.25 * h], [0.45 * w, 0.85 * h]])
start_pts = (glitch @ np.c_[true_pts, np.ones(3)].T).T[:, :2]     # given starting coordinates
A, b, M = solve_affine(start_pts, true_pts)                         # glitched -> true
fixed = cv2.warpAffine(glitched, M[:2], (w, h))

np.set_printoptions(suppress=True, precision=3)
print('Start (glitched) -> end (true) landmarks:')
for s, e in zip(start_pts, true_pts):
    print(f'  ({s[0]:7.1f}, {s[1]:7.1f}) -> ({e[0]:7.1f}, {e[1]:7.1f})')
print('Linear system A p = b:\nA =\n', A, '\nb =', b)
print('Solved affine matrix (6 unknowns a..f):\n', M)
print('cv2.getAffineTransform gives the same:', np.allclose(M[:2], cv2.getAffineTransform(start_pts.astype(np.float32), true_pts.astype(np.float32)), atol=1e-3))
valid = cv2.warpAffine(cv2.warpAffine(np.full((h, w), 255, np.uint8), glitch[:2], (w, h)), M[:2], (w, h)) > 0
print(f'Mean error vs original on recovered pixels: {np.abs(fixed.astype(int) - img.astype(int))[valid].mean():.1f} grey levels')

fig, axes = plt.subplots(1, 3, figsize=(17, 6))
for ax, im, ttl, pts in zip(axes, [img, glitched, fixed], ['Original', 'Glitched (squish, slant, rotate, move)', 'Fixed with solved affine'],
                            [true_pts, start_pts, true_pts]):
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_title(ttl, fontsize=12); ax.axis('off')
    ax.scatter(pts[:, 0], pts[:, 1], c=['red', 'lime', 'cyan'], s=60)
plt.tight_layout()
plt.savefig('L03-T07_result.png', dpi=110, bbox_inches='tight')
plt.show()
