"""Lab 07 Q1(c): Homogeneous Coordinates of a 2D Point

Run: python L07_Q1c.py [x y]

Approach:
1. The 2D point p = (x, y) becomes the homogeneous vector [x, y, 1]. Any non-zero multiple [wx, wy, w]
   is the same point; convert back by dividing by the last coordinate: (X/W, Y/W).
2. Show why the extra coordinate is useful:
   a. Translation becomes a matrix product: with 2x2 matrices, A @ (0, 0) is always (0, 0), so moving a
      point needs a separate addition; with [x, y, 1] a 3x3 matrix does it.
   b. Several transforms combine into ONE matrix by multiplication (rotate, then translate, ...).
   c. Projective transforms (homographies) and perspective projection need the division by W.
   d. W = 0 represents points at infinity (directions), e.g. where parallel lines meet.
3. Print every step; the figure shows the point, its scaled copies on the ray through the origin
   (all the same 2D point) and the translated/rotated point.

Answers:
- Why the extra coordinate: it turns translation, rotation, scaling and projection into one uniform
  operation (matrix multiplication), so a whole chain of transforms is a single matrix; it lets a
  homography and the pinhole camera model x = K [R | t] X be written linearly, the perspective division
  by W producing the "far things look smaller" effect; and it can represent points at infinity
  (vanishing points) with W = 0, which ordinary coordinates cannot.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt

x, y = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else (3.0, 2.0)
p = np.array([x, y, 1.0])
print(f'2D point ({x}, {y}) -> homogeneous {p}')
for wgt in (2, 5, -1):
    q = wgt * p
    print(f'  {q} represents ({q[0] / q[2]:g}, {q[1] / q[2]:g}) - same point (divide by W = {q[2]:g})')

T = np.array([[1, 0, 4], [0, 1, -1], [0, 0, 1]], float)
t = np.deg2rad(90)
R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
print('\nTranslation by (4, -1) as ONE matrix product:\n', T, '@', p, '=', T @ p)
A = np.eye(2)
print(f'With a 2x2 matrix the origin cannot move: A @ (0, 0) = {A @ np.zeros(2)} for every A')
M = T @ R
print('\nRotate 90 deg THEN translate = one matrix M = T @ R:\n', np.round(M, 3), '\nM @ p =', np.round(M @ p, 3))
H = np.array([[1, 0, 0], [0, 1, 0], [0.1, 0.05, 1]])
hp = H @ p
print(f'\nProjective transform H @ p = {hp} -> divide by W={hp[2]:.2f} -> ({hp[0] / hp[2]:.3f}, {hp[1] / hp[2]:.3f})')
print('Point at infinity (direction (1, 1)): [1, 1, 0] - W = 0 cannot be divided, it is a direction, not a position')

fig, ax = plt.subplots(figsize=(8, 7))
for wgt in (1, 2, 3):
    ax.scatter(wgt * x, wgt * y, color='gray', s=30)
    ax.annotate(f'[{wgt * x:g}, {wgt * y:g}, {wgt}]', (wgt * x, wgt * y), textcoords='offset points', xytext=(5, 5))
ax.plot([0, 3 * x], [0, 3 * y], 'k--', lw=0.8, label='all scaled copies = same point')
ax.scatter(x, y, color='red', s=80, label=f'p = ({x:g}, {y:g})', zorder=3)
q = (T @ p)[:2]
ax.scatter(*q, color='green', s=80, label=f'T p = ({q[0]:g}, {q[1]:g})', zorder=3)
r = (M @ p)[:2]
ax.scatter(*r, color='blue', s=80, label=f'T R p = ({r[0]:.3g}, {r[1]:.3g})', zorder=3)
ax.axhline(0, color='k', lw=0.5); ax.axvline(0, color='k', lw=0.5)
ax.set_aspect('equal'); ax.grid(alpha=0.3); ax.legend(); ax.set_title('Homogeneous coordinates of a 2D point')
plt.tight_layout()
plt.savefig('L07-Q1c_result.png', dpi=110, bbox_inches='tight')
plt.show()
