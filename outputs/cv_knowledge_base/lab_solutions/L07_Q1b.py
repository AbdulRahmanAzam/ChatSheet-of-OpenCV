"""Lab 07 Q1(b): 3D Transformations - rotate and move an object along the x, y and z axes

Run: python L07_Q1b.py

Approach:
1. The object is a unit cube (8 vertices, 12 edges) in homogeneous 3D coordinates [X, Y, Z, 1].
2. 4x4 matrices built with NumPy:
   Rx(a) = [[1,0,0,0],[0,cos,-sin,0],[0,sin,cos,0],[0,0,0,1]], Ry(a) and Rz(a) likewise, and a 3D
   translation T(tx, ty, tz) = identity with [tx, ty, tz] in the last column.
3. Panels: original, rotated 45 degrees about x, about y, about z, translated, and the combination
   T @ Rz @ Ry @ Rx (order matters: the rightmost matrix is applied first).
4. A second row projects each 3D result onto an image with a pinhole camera (f = 500, camera 6 units
   away) to show what a camera would see: moving along z changes the apparent size (perspective).

Observations:
- Rotation about an axis leaves the coordinates along that axis unchanged (printed); edge lengths stay 1.
- Translation along z (towards/away from the camera) makes the cube look bigger/smaller in the image,
  translation along x/y only moves it.
"""
import numpy as np
import matplotlib.pyplot as plt

ANGLE = 45
F, CAM_Z = 500, 6.0


def Rx(a):
    c, s = np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]])


def Ry(a):
    c, s = np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]])


def Rz(a):
    c, s = np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


def T(tx, ty, tz):
    M = np.eye(4)
    M[:3, 3] = [tx, ty, tz]
    return M


V = np.array([[x, y, z, 1] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)], float).T
EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(np.abs(V[:3, i] - V[:3, j])) == 1]

cases = {'Original': np.eye(4), f'Rotate {ANGLE} about x': Rx(ANGLE), f'Rotate {ANGLE} about y': Ry(ANGLE),
         f'Rotate {ANGLE} about z': Rz(ANGLE), 'Translate (1, 0.5, -2)': T(1, 0.5, -2),
         'T @ Rz @ Ry @ Rx': T(1, 0.5, -2) @ Rz(ANGLE) @ Ry(ANGLE) @ Rx(ANGLE)}

np.set_printoptions(precision=3, suppress=True)
fig = plt.figure(figsize=(24, 8))
for k, (name, M) in enumerate(cases.items()):
    P = M @ V
    lengths = [np.linalg.norm(P[:3, i] - P[:3, j]) for i, j in EDGES]
    print(f'{name}:\n{M}\n  vertex 7 {V[:3, 7]} -> {P[:3, 7]}, edge lengths {min(lengths):.3f}..{max(lengths):.3f}')
    ax = fig.add_subplot(2, len(cases), k + 1, projection='3d')
    for i, j in EDGES:
        ax.plot(*V[:3, [i, j]], color='lightgray', lw=1)
        ax.plot(*P[:3, [i, j]], color='crimson', lw=2)
    ax.set_xlim(-2, 2); ax.set_ylim(-2, 2); ax.set_zlim(-3, 1.5)
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z'); ax.set_title(name, fontsize=11)
    # pinhole projection: camera on the +z axis looking towards -z
    depth = CAM_Z - P[2]
    u, v = F * P[0] / depth, F * P[1] / depth
    ax2 = fig.add_subplot(2, len(cases), len(cases) + k + 1)
    for i, j in EDGES:
        ax2.plot(u[[i, j]], v[[i, j]], color='navy', lw=2)
    ax2.set_xlim(-250, 250); ax2.set_ylim(-250, 250); ax2.set_aspect('equal'); ax2.set_title('camera view', fontsize=10)
plt.tight_layout()
plt.savefig('L07-Q1b_result.png', dpi=100, bbox_inches='tight')
plt.show()
