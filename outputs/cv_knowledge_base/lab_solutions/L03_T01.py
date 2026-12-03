"""Lab 03 Task 1: The Tiny Fingerprint (Linear - Scale)

Run: python L03_T01.py <fingerprint image>

Approach:
1. Build the 2x2 scaling matrix by hand: S = [[sx, 0], [0, sy]] with sx = 2 (x-axis), sy = 3 (y-axis).
   (The sheet's factors are constants below; change SX / SY to the values your sheet gives.)
2. A linear 2x2 matrix scales about the origin (top-left corner), so the print would grow down-right and
   leave the screen centre. To keep it centred: move the image centre c to the origin, scale, move it to
   the centre of the output canvas c'. In 3x3 form: M = T(c') @ S3 @ T(-c), i.e. the translation part is
   t = c' - S c.
3. Output canvas = (sx*W, sy*H) so the whole enlarged print fits; cv2.warpAffine applies the top 2 rows.
4. Check: the source centre maps exactly to the canvas centre (printed).

Observations:
- Bilinear interpolation (INTER_LINEAR) fills the new pixels; ridges look smooth but no new detail is
  created, enlarging only makes the existing ridges bigger.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

SX, SY = 2.0, 3.0            # enlargement along x and y

path = sys.argv[1] if len(sys.argv) > 1 else 'fingerprint.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
h, w = img.shape[:2]

S = np.array([[SX, 0.0],
              [0.0, SY]])                         # the 2x2 linear scaling matrix
out_w, out_h = int(round(SX * w)), int(round(SY * h))
c = np.array([(w - 1) / 2, (h - 1) / 2])            # centre of the source
c_new = np.array([(out_w - 1) / 2, (out_h - 1) / 2])  # centre of the output screen
t = c_new - S @ c                                   # translation that keeps the centre fixed on screen
M = np.hstack([S, t[:, None]])                      # 2x3 matrix for warpAffine

enlarged = cv2.warpAffine(img, M, (out_w, out_h), flags=cv2.INTER_LINEAR)
print('2x2 scaling matrix S:\n', S)
print('Centring translation t = c_new - S c =', np.round(t, 2))
print('Full 2x3 matrix [S | t]:\n', np.round(M, 3))
print(f'Source centre {c} -> {S @ c + t} (canvas centre {c_new})')
print(f'Size {w}x{h} -> {out_w}x{out_h}')

fig, axes = plt.subplots(1, 2, figsize=(12, 7), gridspec_kw={'width_ratios': [w, out_w]})
axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); axes[0].set_title(f'Original {w}x{h}')
axes[1].imshow(cv2.cvtColor(enlarged, cv2.COLOR_BGR2RGB)); axes[1].set_title(f'Scaled x{SX:g}, y{SY:g}, centred ({out_w}x{out_h})')
axes[1].plot(*c_new, 'r+', markersize=20, mew=2)
for ax in axes:
    ax.axis('off')
plt.tight_layout()
plt.savefig('L03-T01_result.png', dpi=110, bbox_inches='tight')
plt.show()
