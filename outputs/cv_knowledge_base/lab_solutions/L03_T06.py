"""Lab 03 Task 6: The Architect's Blueprint (Similarity Transformation)

Run: python L03_T06.py <blueprint image>

Approach:
1. Simulate the import problem: the blueprint is too small (scale 0.45), rotated (-25 degrees) and placed
   in the bottom-right corner of the page.
2. Fix it in ONE step with a similarity matrix built from scale, rotation and translation (3x3 each):
       M = T(page_centre) @ R(+25) @ S(1/0.45) @ T(-current_centre)
   Its top-left 2x2 block is s*R, so it scales uniformly and rotates: angles and shape proportions are
   kept, only size, orientation and position change.
3. Check: angle between two blueprint edges is still 90 degrees after the transform, and the restored
   image matches the correctly placed blueprint.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

BAD_SCALE, BAD_ANGLE = 0.45, -25.0


def T(tx, ty):
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], float)


def R(deg):
    t = np.deg2rad(deg)
    return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])


def S(s):
    return np.diag([s, s, 1.0])


path = sys.argv[1] if len(sys.argv) > 1 else 'blueprint.jpg'
bp = cv2.imread(path)
if bp is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
h, w = bp.shape[:2]
W, H = int(w * 1.3), int(h * 1.3)                       # the software page
page_c = np.array([W / 2, H / 2])
place = T(*(page_c - [w / 2, h / 2]))                   # correct placement: centred, full size

# Damage: shrink, rotate and push into the bottom-right corner
corner_c = np.array([W * 0.78, H * 0.75])
damage = T(*corner_c) @ R(BAD_ANGLE) @ S(BAD_SCALE) @ T(*-page_c) @ place
imported = cv2.warpAffine(bp, damage[:2], (W, H), borderValue=(255, 255, 255))

# One similarity matrix fixes all three problems at once
M = T(*page_c) @ R(-BAD_ANGLE) @ S(1 / BAD_SCALE) @ T(*-corner_c)
fixed = cv2.warpAffine(imported, M[:2], (W, H), borderValue=(255, 255, 255))
target = cv2.warpAffine(bp, place[:2], (W, H), borderValue=(255, 255, 255))

A = M[:2, :2]
s = np.sqrt(abs(np.linalg.det(A)))
print('Single 3x3 similarity matrix M:\n', np.round(M, 3))
print(f'Scale factor s = {s:.3f} (1/{BAD_SCALE}), rotation = {np.degrees(np.arctan2(A[1, 0], A[0, 0])):.1f} deg')
e1, e2 = A @ [1, 0], A @ [0, 1]
print(f'Angle between the blueprint axes after transform: {np.degrees(np.arccos(e1 @ e2 / np.linalg.norm(e1) / np.linalg.norm(e2))):.2f} deg (angles preserved)')
print(f'Mean difference fixed vs correctly placed: {np.abs(fixed.astype(int) - target.astype(int)).mean():.2f} grey levels '
      '(small: detail lost when the import shrank it)')

fig, axes = plt.subplots(1, 3, figsize=(17, 6))
for ax, im, t in zip(axes, [target, imported, fixed], ['Correct blueprint placement', 'Imported: small, rotated, in a corner',
                                                    'Fixed with ONE similarity matrix']):
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_title(t, fontsize=12); ax.axis('off')
plt.tight_layout()
plt.savefig('L03-T06_result.png', dpi=110, bbox_inches='tight')
plt.show()
