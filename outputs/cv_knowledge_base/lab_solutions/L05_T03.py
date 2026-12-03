"""Lab 05 Task 3: Quality-Control System Using Otsu's Thresholding

Run: python L05_T03.py <objects image, e.g. coins>

Approach:
1. Convert to grayscale and plot its histogram (two peaks: objects and background).
2. Otsu: cv2.threshold(gray, 0, 255, THRESH_BINARY + THRESH_OTSU); the returned value is the threshold
   Otsu chose. THRESH_BINARY_INV is used automatically when the objects are darker than the background
   (decided from the image border, which is background), so objects are white in the mask.
3. Repeat with slightly changed images: lower contrast (0.6*I + 50) and a 5x5 Gaussian blur.
4. Compare the selected thresholds; the vertical lines on the histograms show where Otsu cut.

Answers:
- Why Otsu is useful: it tries every threshold and picks the one that minimises the within-class variance
  (equivalently maximises the between-class variance) of the two groups, so the programmer does not need
  to know the value in advance. When lighting or contrast changes, the histogram moves and Otsu moves the
  threshold with it (seen in the table), which a hard-coded value cannot do.
- Limit: it assumes a two-peak histogram; with uneven lighting or more than two classes it fails.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else 'coins.jpg'
gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
if gray is None:
    print(f'Error: could not load {path}')
    sys.exit(1)

border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
dark_objects = border.mean() > gray.mean()           # bright background -> objects are dark
flag = cv2.THRESH_BINARY_INV if dark_objects else cv2.THRESH_BINARY

versions = {'Original': gray,
            'Low contrast (0.6 I + 50)': cv2.convertScaleAbs(gray, alpha=0.6, beta=50),
            'Gaussian blur 5x5': cv2.GaussianBlur(gray, (5, 5), 0)}
print(f'Objects are {"darker" if dark_objects else "brighter"} than the background -> '
      f'{"THRESH_BINARY_INV" if dark_objects else "THRESH_BINARY"} + THRESH_OTSU')
print(f'{"version":<28}{"Otsu T":>8}{"object %":>10}{"objects":>9}')
results = {}
for name, img in versions.items():
    t, mask = cv2.threshold(img, 0, 255, flag + cv2.THRESH_OTSU)
    n = cv2.connectedComponentsWithStats(mask)[2][1:, cv2.CC_STAT_AREA]
    results[name] = (t, mask)
    print(f'{name:<28}{t:8.0f}{100 * (mask > 0).mean():10.1f}{int((n > 50).sum()):9d}')

fig, axes = plt.subplots(3, 3, figsize=(16, 13))
for row, (name, img) in enumerate(versions.items()):
    t, mask = results[name]
    axes[row, 0].imshow(img, cmap='gray', vmin=0, vmax=255); axes[row, 0].set_title(name)
    axes[row, 1].hist(img.ravel(), bins=256, range=(0, 256), color='gray'); axes[row, 1].axvline(t, color='r', lw=2)
    axes[row, 1].set_title(f'Histogram, Otsu T = {t:.0f}')
    axes[row, 2].imshow(mask, cmap='gray'); axes[row, 2].set_title('Otsu binary mask')
    axes[row, 0].axis('off'); axes[row, 2].axis('off')
plt.tight_layout()
plt.savefig('L05-T03_result.png', dpi=100, bbox_inches='tight')
plt.show()
