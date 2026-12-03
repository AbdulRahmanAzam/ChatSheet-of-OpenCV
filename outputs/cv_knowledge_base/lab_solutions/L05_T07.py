"""Lab 05 Task 7: Separating Touching Coins in an Automated Counting System (marker-based watershed)

Run: python L05_T07.py <coins image>

Approach (the stages of the Lab 05 manual):
1. Preprocessing: grayscale.
2. Thresholding: Otsu; THRESH_BINARY_INV when the coins are darker than the background (decided from the
   image border), so coins are white.
3. Noise removal: morphological opening 3x3, 2 iterations.
4. Sure background: dilate the opening 3 times (everything outside is certainly background).
5. Distance transform (DIST_L2, mask 5): each coin pixel gets its distance to the nearest background pixel;
   coin centres are the peaks.
6. Sure foreground: distance > 0.5 * max (only the cores of the coins, which do not touch each other).
7. Unknown region = sure background - sure foreground (the bands around the touching contacts).
8. Marker labeling: cv2.connectedComponents on the sure foreground; +1 so background is 1; unknown = 0.
9. cv2.watershed floods from the markers; where two floods meet it writes -1.
10. Boundary visualisation: -1 pixels painted red on the image.

Observations:
- Counting connected regions of the plain threshold gives far fewer objects than coins (touching coins
  form one region); watershed gives one region per coin (both counts printed).
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

FG_FRACTION = 0.5

path = sys.argv[1] if len(sys.argv) > 1 else 'coins.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
flag = cv2.THRESH_BINARY_INV if border.mean() > gray.mean() else cv2.THRESH_BINARY
t, thresh = cv2.threshold(gray, 0, 255, flag + cv2.THRESH_OTSU)
kernel = np.ones((3, 3), np.uint8)
opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
sure_bg = cv2.dilate(opening, kernel, iterations=3)
dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
_, sure_fg = cv2.threshold(dist, FG_FRACTION * dist.max(), 255, 0)
sure_fg = np.uint8(sure_fg)
unknown = cv2.subtract(sure_bg, sure_fg)
n_markers, markers = cv2.connectedComponents(sure_fg)
markers = markers + 1
markers[unknown == 255] = 0
markers = cv2.watershed(img, markers)
result = img.copy()
result[markers == -1] = (0, 0, 255)

plain_count = cv2.connectedComponents(opening)[0] - 1
regions = len(set(np.unique(markers)) - {-1, 1})
print(f'Otsu threshold: {t:.0f} ({"inverted" if flag == cv2.THRESH_BINARY_INV else "normal"})')
print(f'Connected regions in the plain threshold: {plain_count}  (touching coins merge)')
print(f'Foreground markers: {n_markers - 1};  watershed regions (coins): {regions}')

panels = [(img, 'Original'), (thresh, f'Threshold (Otsu {t:.0f})'), (sure_bg, 'Sure background'),
          (dist, 'Distance transform'), (sure_fg, f'Sure foreground (> {FG_FRACTION} max)'), (unknown, 'Unknown region'),
          (result, f'Final watershed: {regions} coins')]
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
for ax, (im, ttl) in zip(axes.flat, panels):
    if im.ndim == 3:
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    else:
        ax.imshow(im, cmap='jet' if im.dtype != np.uint8 else 'gray')
    ax.set_title(ttl, fontsize=12)
axes.flat[7].imshow(markers, cmap='tab20'); axes.flat[7].set_title('Marker labels after watershed')
for ax in axes.flat:
    ax.axis('off')
plt.tight_layout()
plt.savefig('L05-T07_result.png', dpi=100, bbox_inches='tight')
plt.show()
