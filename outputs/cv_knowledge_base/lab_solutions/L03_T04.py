"""Lab 03 Task 4: The Hidden Treasure Map (Affine - Translation)

Run: python L03_T04.py <map image>

Approach:
1. A 2x2 matrix cannot move the origin (A @ 0 = 0), so translation needs homogeneous coordinates:
   [x', y', 1]^T = T [x, y, 1]^T with T = [[1, 0, tx], [0, 1, ty], [0, 0, 1]].
2. Simulate the misalignment: the "X" (here: the map centre) is hidden 150 px to the LEFT and 80 px UP,
   i.e. the map was shifted by (-150, -80) and its left/top part fell off the screen.
3. Fix: translate by (+150, +80). OpenCV image axes point right (+x) and DOWN (+y), so "up" is negative y.
4. Apply the top two rows with cv2.warpAffine and mark the X before and after.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

HIDDEN = (-150, -80)        # where the map was pushed: 150 px left, 80 px up


def translation(tx, ty):
    return np.array([[1.0, 0.0, tx],
                     [0.0, 1.0, ty],
                     [0.0, 0.0, 1.0]])


path = sys.argv[1] if len(sys.argv) > 1 else 'treasure_map.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
h, w = img.shape[:2]
x_mark = np.array([w * 0.5, h * 0.5, 1.0])          # "X marks the spot"
marked = img.copy()
cv2.drawMarker(marked, (int(x_mark[0]), int(x_mark[1])), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 60, 6)

T_damage = translation(*HIDDEN)
misaligned = cv2.warpAffine(marked, T_damage[:2], (w, h))
T_fix = translation(-HIDDEN[0], -HIDDEN[1])         # +150 right, +80 down
restored = cv2.warpAffine(misaligned, T_fix[:2], (w, h))

print('Damage matrix (150 px left, 80 px up):\n', T_damage)
print('Correcting 3x3 translation matrix:\n', T_fix)
print('X position: original', x_mark[:2], '-> misaligned', (T_damage @ x_mark)[:2], '-> fixed', (T_fix @ T_damage @ x_mark)[:2])
print('T_fix @ T_damage = identity:', np.allclose(T_fix @ T_damage, np.eye(3)))

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
for ax, im, t in zip(axes, [marked, misaligned, restored], ['Map with X', 'Misaligned (150 left, 80 up)',
                                                         'Translated back by (+150, +80)']):
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_title(t, fontsize=12); ax.axis('off')
plt.tight_layout()
plt.savefig('L03-T04_result.png', dpi=110, bbox_inches='tight')
plt.show()
