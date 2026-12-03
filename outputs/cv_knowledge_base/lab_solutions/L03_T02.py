"""Lab 03 Task 2: The Dizzy Satellite (Linear - Rotation)

Run: python L03_T02.py <aerial city image>

Approach:
1. Simulate the damage: rotate the photo 45 degrees (the satellite's tilt) with our own matrix.
2. The 2x2 rotation matrix from sine and cosine: R(theta) = [[cos t, -sin t], [sin t, cos t]].
   Undoing a +45 degree tilt means applying R(-45).
3. New canvas size so no corner is chopped: a W x H image rotated by theta needs
   W' = |W cos t| + |H sin t| and H' = |W sin t| + |H cos t|.
4. Rotate about the image centre and place it at the centre of the bigger canvas:
   translation t = c' - R c, matrix [R | t] for cv2.warpAffine.

Observations:
- The tilted image is larger than the original (black corners); after rotating back by -45 degrees the
  city is upright again ("true north") and no part of it is cut, because the canvas was enlarged.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

TILT = 45.0      # degrees the satellite image is rotated (counter-clockwise in image display)


def rotation_2x2(deg):
    t = np.deg2rad(deg)
    return np.array([[np.cos(t), -np.sin(t)],
                     [np.sin(t), np.cos(t)]])


def rotate_full(img, deg):
    """Rotate about the centre with a hand-made matrix; enlarge the canvas so nothing is cut."""
    h, w = img.shape[:2]
    R = rotation_2x2(deg)
    t = np.deg2rad(deg)
    new_w = int(np.ceil(abs(w * np.cos(t)) + abs(h * np.sin(t))))
    new_h = int(np.ceil(abs(w * np.sin(t)) + abs(h * np.cos(t))))
    c, c_new = np.array([w / 2, h / 2]), np.array([new_w / 2, new_h / 2])
    M = np.hstack([R, (c_new - R @ c)[:, None]])
    return cv2.warpAffine(img, M, (new_w, new_h)), R, M, (new_w, new_h)


path = sys.argv[1] if len(sys.argv) > 1 else 'satellite_city.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
h, w = img.shape[:2]

tilted, R_tilt, _, size_tilt = rotate_full(img, TILT)          # the damaged photo
fixed, R_fix, M_fix, size_fix = rotate_full(tilted, -TILT)    # spin it back
# Crop the original-size region from the centre of the restored canvas to compare with the original.
fh, fw = fixed.shape[:2]
y0, x0 = (fh - h) // 2, (fw - w) // 2
restored = fixed[y0:y0 + h, x0:x0 + w]
err = np.abs(restored.astype(int) - img.astype(int))[10:-10, 10:-10].mean()

print(f'Rotation matrix used to fix (theta = {-TILT} deg):\n{np.round(R_fix, 4)}')
print(f'Original {w}x{h}; tilted canvas {size_tilt[0]}x{size_tilt[1]} '
      f'(= |W cos| + |H sin| , |W sin| + |H cos|); restored canvas {size_fix[0]}x{size_fix[1]}')
print(f'Full 2x3 matrix [R | t]:\n{np.round(M_fix, 2)}')
print(f'Mean absolute difference restored vs original (interpolation only): {err:.1f} grey levels')

fig, axes = plt.subplots(1, 3, figsize=(17, 6))
for ax, im, t in zip(axes, [img, tilted, restored], ['Original (true north)', f'Satellite photo, tilted {TILT:g} deg',
                                                  f'Fixed with R({-TILT:g}), no corners cut']):
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_title(t, fontsize=12); ax.axis('off')
plt.tight_layout()
plt.savefig('L03-T02_result.png', dpi=110, bbox_inches='tight')
plt.show()
