"""Lab 01 Task 7: Matrix-Based Rotation & Adaptive Thresholding

Run: python L01_T07.py <document image>

Approach:
1. Load as grayscale (cv2.IMREAD_GRAYSCALE).
2. Global binary threshold: one value (127) for the whole image.
3. Adaptive threshold (Gaussian, block 31, C 10): each pixel is compared with a weighted mean of its
   31x31 neighbourhood minus C, so shading and uneven light do not break the result.
4. cv2.getRotationMatrix2D(centre, 45, 0.8) gives the 2x3 matrix [[a, b, (1-a)cx - b cy], [-b, a, ...]]
   with a = 0.8 cos45, b = 0.8 sin45; cv2.warpAffine applies it. Scale 0.8 keeps the rotated page inside
   the original frame (a 45-degree rotation needs a frame about 1.41x larger for a square image).

Observations:
- Global thresholding loses text where the page is darker and fills bright regions; adaptive keeps the
  strokes everywhere.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

GLOBAL_T = 127
BLOCK, C = 31, 10            # adaptive neighbourhood (odd) and constant
ANGLE, SCALE = 45, 0.8

path = sys.argv[1] if len(sys.argv) > 1 else 'document.jpg'
gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
if gray is None:
    print(f'Error: could not load {path}')
    sys.exit(1)

_, global_bin = cv2.threshold(gray, GLOBAL_T, 255, cv2.THRESH_BINARY)
adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, BLOCK, C)

h, w = gray.shape
M = cv2.getRotationMatrix2D((w / 2, h / 2), ANGLE, SCALE)
print('Rotation matrix (2x3):')
print(np.round(M, 3))

# Map the four corners: do they stay inside the original frame?
corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], float).T
mapped = M @ corners
x0, x1, y0, y1 = mapped[0].min(), mapped[0].max(), mapped[1].min(), mapped[1].max()
inside = x0 >= -1 and x1 <= w + 1 and y0 >= -1 and y1 <= h + 1
print(f'Corners after rotation x: {x0:.0f}..{x1:.0f}, y: {y0:.0f}..{y1:.0f} (frame {w}x{h}) -> '
      f'{"all inside" if inside else "scale 0.8 is not enough for this aspect ratio"}')
if not inside:
    # Scale 0.8 only guarantees a fit for near-square images. Keep the sheet's 0.8 and enlarge the output
    # canvas to the rotated bounding box instead, shifting the matrix so nothing is cut.
    M[0, 2] -= x0
    M[1, 2] -= y0
    w, h = int(np.ceil(x1 - x0)), int(np.ceil(y1 - y0))
    print(f'Output canvas enlarged to {w}x{h}; shifted matrix:\n{np.round(M, 3)}')
rotated = cv2.warpAffine(adaptive, M, (w, h), borderValue=0)

titles = ['Grayscale', f'Global threshold T={GLOBAL_T}', f'Adaptive (Gaussian, {BLOCK}, C={C})',
          f'Adaptive rotated {ANGLE} deg, scale {SCALE}']
fig, axes = plt.subplots(1, 4, figsize=(18, 5))
for ax, im, t in zip(axes, [gray, global_bin, adaptive, rotated], titles):
    ax.imshow(im, cmap='gray'); ax.set_title(t, fontsize=11); ax.axis('off')
plt.tight_layout()
plt.savefig('L01-T07_result.png', dpi=120, bbox_inches='tight')
plt.show()
