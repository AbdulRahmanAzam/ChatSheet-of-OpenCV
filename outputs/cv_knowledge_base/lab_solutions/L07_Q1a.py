"""Lab 07 Q1(a): 2D Transformations - translation, rotation, scaling and shearing

Run: python L07_Q1a.py <image>

Approach:
1. Every transform is written as a 3x3 matrix in homogeneous coordinates, built with NumPy:
   translation T = [[1,0,tx],[0,1,ty],[0,0,1]], rotation R = [[cos,-sin,0],[sin,cos,0],[0,0,1]] (about
   the image centre: T(c) R T(-c)), scaling S = diag(sx, sy, 1) (about the centre), shear
   Sh = [[1,kx,0],[ky,1,0],[0,0,1]].
2. cv2.warpAffine applies the top two rows of each matrix. Output canvas = input size, so you can see
   what moves out of the frame.
3. A coloured square marker at a fixed spot of the image, and the image corners mapped by each matrix,
   show how position and shape change (printed table).

Observations:
- Translation: position changes, shape and size do not.
- Rotation: orientation changes; lengths and angles stay the same (rigid).
- Scaling: size changes (non-uniform scaling also changes the proportions); angles stay only for
  uniform scaling.
- Shear: rectangles become parallelograms; parallel lines stay parallel but right angles are lost.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

TX, TY = 80, 50          # translation in pixels
ANGLE = 30               # rotation in degrees (counter-clockwise)
SX, SY = 0.6, 0.8        # scale factors
KX, KY = 0.3, 0.0        # shear factors


def T(tx, ty):
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], float)


path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
h, w = img.shape[:2]
c = (w / 2, h / 2)
t = np.deg2rad(ANGLE)
R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
mats = {
    f'Translation ({TX}, {TY})': T(TX, TY),
    f'Rotation {ANGLE} deg (about centre)': T(*c) @ R @ T(-c[0], -c[1]),
    f'Scaling ({SX}, {SY}) (about centre)': T(*c) @ np.diag([SX, SY, 1.0]) @ T(-c[0], -c[1]),
    f'Shear (kx={KX}, ky={KY})': np.array([[1, KX, 0], [KY, 1, 0], [0, 0, 1]], float),
}
corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], float).T

np.set_printoptions(precision=3, suppress=True)
print(f'Image {w}x{h}')
results = [('Original', img)]
for name, M in mats.items():
    out = cv2.warpAffine(img, M[:2], (w, h))
    q = (M @ corners)[:2].T
    side_a, side_b = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])
    ang = np.degrees(np.arccos(np.dot(q[1] - q[0], q[3] - q[0]) / (side_a * side_b)))
    print(f'\n{name}\nmatrix:\n{M}\ncorners -> {q.round(1).tolist()}\n'
          f'top edge {side_a:.0f}px (was {w}), left edge {side_b:.0f}px (was {h}), corner angle {ang:.1f} deg')
    cv2.polylines(out, [q.astype(np.int32)], True, (0, 255, 255), 2)
    results.append((name, out))

fig, axes = plt.subplots(1, 5, figsize=(25, 5))
for ax, (name, im) in zip(axes, results):
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_title(name, fontsize=12); ax.axis('off')
plt.tight_layout()
plt.savefig('L07-Q1a_result.png', dpi=110, bbox_inches='tight')
plt.show()
