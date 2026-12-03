"""Lab 03 Task 5: The Robot's Assembly Line (Rigid Transformation)

Run: python L03_T05.py <microchip image>

Approach:
1. Simulate the conveyor belt: the chip arrives rotated sideways (CHIP_ANGLE) and off-centre (CHIP_SHIFT).
2. Build the correction from two 3x3 matrices: a rotation about the chip's current centre and a
   translation to the gripper (canvas centre):
       R_about_c = T(c) @ R(-angle) @ T(-c),   T_move = T(gripper - c)
       M = T_move @ R_about_c                 (one single 3x3 matrix, applied in one warp)
3. A rigid transform has det(R) = 1 and R^T R = I: distances and angles are kept, so the chip's shape and
   size are unchanged (checked by comparing the distance between two chip corners before and after).
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

CHIP_ANGLE = 90.0          # sideways
CHIP_SHIFT = (70, 40)      # px off-centre (right, down)


def T(tx, ty):
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], float)


def R(deg):
    t = np.deg2rad(deg)
    return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])


path = sys.argv[1] if len(sys.argv) > 1 else 'microchip.jpg'
chip = cv2.imread(path)
if chip is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
h, w = chip.shape[:2]
S = int(1.6 * max(w, h))                       # square work area around the gripper
gripper = np.array([S / 2, S / 2])
place = T(gripper[0] - w / 2, gripper[1] - h / 2)          # the chip correctly aligned on the belt

# Damage: rotate about the chip centre and push it off-centre
damage = T(*CHIP_SHIFT) @ T(*gripper) @ R(CHIP_ANGLE) @ T(*-gripper) @ place
belt = cv2.warpAffine(chip, damage[:2], (S, S))

# Correction: one rigid matrix (rotation + translation)
c = gripper + np.array(CHIP_SHIFT)                      # where the chip centre is now
M = T(*(gripper - c)) @ T(*c) @ R(-CHIP_ANGLE) @ T(*-c)
aligned = cv2.warpAffine(belt, M[:2], (S, S))
target = cv2.warpAffine(chip, place[:2], (S, S))

Rpart = M[:2, :2]
p, q = np.array([0, 0, 1.0]), np.array([w - 1, 0, 1.0])
d_before = np.linalg.norm((place @ p - place @ q)[:2])
d_after = np.linalg.norm((M @ damage @ p - M @ damage @ q)[:2])
print('Single 3x3 rigid matrix M:\n', np.round(M, 3))
print(f'det(R) = {np.linalg.det(Rpart):.4f}, R^T R = I: {np.allclose(Rpart.T @ Rpart, np.eye(2))}')
print(f'Corner distance before {d_before:.1f}px, after {d_after:.1f}px (shape preserved)')
print(f'Max pixel error vs correctly placed chip: {np.abs(aligned.astype(int) - target.astype(int)).mean():.2f} (mean)')

fig, axes = plt.subplots(1, 3, figsize=(16, 6))
for ax, im, t in zip(axes, [target, belt, aligned], ['Gripper position (target)', 'Chip on the belt (rotated, off-centre)',
                                                  'After one rigid 3x3 transform']):
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_title(t, fontsize=12); ax.axis('off')
    ax.plot(*gripper, 'g+', markersize=25, mew=3)
plt.tight_layout()
plt.savefig('L03-T05_result.png', dpi=110, bbox_inches='tight')
plt.show()
