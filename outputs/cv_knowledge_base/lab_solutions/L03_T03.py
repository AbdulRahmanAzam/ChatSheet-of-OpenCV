"""Lab 03 Task 3: The Fast Train Barcode (Linear - Shear)

Run: python L03_T03.py <barcode image>

Approach:
1. Simulate the motion blur slant: a horizontal shear x' = x + k*y with k = SHEAR (rows lower in the image
   move further right, so vertical bars lean to the right).
2. The 2x2 shear matrix is Sh(k) = [[1, k], [0, 1]]. To push the pixels back, apply Sh(-k): its product
   with Sh(k) is the identity, so the bars become vertical again.
3. Canvas width W + |k|*H so the slanted image is not cut; after fixing, the extra columns are cropped.
4. Check that the bars are vertical: each bar's column position should be the same in the top and bottom
   rows. We compare the column profile of the top quarter with the bottom quarter (correlation).
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

SHEAR = 0.35     # slant of the damaged scan (x moves 0.35 px right per row)


def shear_x(img, k, out_w):
    S = np.array([[1.0, k], [0.0, 1.0]])            # 2x2 shear matrix
    M = np.hstack([S, np.zeros((2, 1))])
    if k < 0:                                       # keep the result on the canvas
        M[0, 2] = -k * (img.shape[0] - 1)
    return cv2.warpAffine(img, M, (out_w, img.shape[0]), borderValue=(255, 255, 255)), S, M


def verticality(img):
    """Correlation of the top-quarter and bottom-quarter column profiles (1.0 = perfectly vertical bars)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
    q = g.shape[0] // 4
    a, b = g[q:2 * q].mean(0), g[2 * q:3 * q].mean(0)
    return float(np.corrcoef(a, b)[0, 1])


path = sys.argv[1] if len(sys.argv) > 1 else 'barcode.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
h, w = img.shape[:2]
extra = int(np.ceil(abs(SHEAR) * h))

slanted, S_damage, _ = shear_x(img, SHEAR, w + extra)
fixed_full, S_fix, M_fix = shear_x(slanted, -SHEAR, w + 2 * extra)
fixed = fixed_full[:, extra:extra + w]

print('Damage shear matrix:\n', S_damage)
print('Correcting shear matrix (2x2):\n', S_fix)
print('Sh(-k) @ Sh(k) =\n', S_fix @ S_damage)
print(f'Bar verticality (1 = vertical): original {verticality(img):.3f}, slanted {verticality(slanted):.3f}, '
      f'fixed {verticality(fixed):.3f}')

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
for ax, im, t in zip(axes, [img, slanted, fixed], ['Original barcode', f'Slanted scan (shear k={SHEAR})',
                                                  f'Fixed with [[1, {-SHEAR}], [0, 1]]']):
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_title(t, fontsize=12); ax.axis('off')
plt.tight_layout()
plt.savefig('L03-T03_result.png', dpi=110, bbox_inches='tight')
plt.show()
