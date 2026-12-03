"""Lab 03 Task 10: The Master Forger (Full Hierarchy Challenge)

Run: python L03_T10.py <painting image> <museum wall image> [x1 y1 ... x4 y4]

Approach (one matrix per level of the hierarchy, all 3x3):
1. Linear (scale): S = diag(s, s, 1) shrinks the painting (s = 0.5).
2. Rigid (rotation + translation): Rg = T(t) @ R(theta) moves the shrunken painting near the frame.
3. Projective: H_p = getPerspectiveTransform(painting corners after S and Rg -> the frame's 4 corners)
   bends it into the frame's 3D perspective.
4. The whole chain is ONE matrix: M = H_p @ Rg @ S; warpPerspective applies it, and a warped mask pastes
   only the painting pixels onto the wall.
The frame's corners (top-left, top-right, bottom-right, bottom-left) come from the command line; without
them a heavily angled frame is placed on the right half of the wall from image-size fractions.

Observations:
- The final corners of the painting land exactly on the frame corners, which shows the projective step
  absorbed the scale and rigid steps (they only decide where the painting starts).
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

SCALE, ANGLE = 0.5, 8.0


def T(tx, ty):
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], float)


def R(deg):
    t = np.deg2rad(deg)
    return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])


def apply(M, pts):
    p = (M @ np.c_[pts, np.ones(len(pts))].T).T
    return (p[:, :2] / p[:, 2:]).astype(np.float32)


pp = sys.argv[1] if len(sys.argv) > 1 else 'painting.jpg'
wp = sys.argv[2] if len(sys.argv) > 2 else 'museum_wall.jpg'
painting, wall = cv2.imread(pp), cv2.imread(wp)
for p, im in [(pp, painting), (wp, wall)]:
    if im is None:
        print(f'Error: could not load {p}')
        sys.exit(1)
ph, pw = painting.shape[:2]
H, W = wall.shape[:2]

if len(sys.argv) >= 11:
    frame = np.float32(sys.argv[3:11]).reshape(4, 2)
else:   # an angled frame on the right of the wall: left edge taller than the right edge
    frame = np.float32([[0.55 * W, 0.15 * H], [0.88 * W, 0.28 * H], [0.88 * W, 0.72 * H], [0.55 * W, 0.85 * H]])

corners = np.float32([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]])
S = np.diag([SCALE, SCALE, 1.0])
c = frame.mean(0)
Rg = T(*(c - [SCALE * pw / 2, SCALE * ph / 2])) @ T(SCALE * pw / 2, SCALE * ph / 2) @ R(ANGLE) @ T(-SCALE * pw / 2, -SCALE * ph / 2)
moved = apply(Rg @ S, corners)
Hp = cv2.getPerspectiveTransform(moved, frame)
M = Hp @ Rg @ S

stage1 = cv2.warpPerspective(painting, S, (W, H))
stage2 = cv2.warpPerspective(painting, Rg @ S, (W, H))
warped = cv2.warpPerspective(painting, M, (W, H))
mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), M, (W, H), flags=cv2.INTER_NEAREST)
result = wall.copy()
result[mask > 0] = warped[mask > 0]
cv2.polylines(result, [frame.astype(np.int32)], True, (40, 40, 40), 4)   # the frame border

np.set_printoptions(suppress=True, precision=4)
print('Linear S:\n', S, '\nRigid Rg:\n', Rg, '\nProjective Hp:\n', Hp, '\nComposite M = Hp @ Rg @ S:\n', M)
print('Painting corners land on the frame corners:', np.allclose(apply(M, corners), frame, atol=0.5))

panels = [(painting, 'Painting'), (stage1, f'1. Linear scale {SCALE}'), (stage2, f'2. Rigid: rotate {ANGLE:g} deg, move near frame'),
          (result, '3. Projective warp into the angled frame')]
fig, axes = plt.subplots(1, 4, figsize=(20, 5.5))
for ax, (im, t) in zip(axes, panels):
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_title(t, fontsize=11); ax.axis('off')
axes[2].plot(*np.vstack([frame, frame[:1]]).T, 'y--')
plt.tight_layout()
plt.savefig('L03-T10_result.png', dpi=110, bbox_inches='tight')
plt.show()
