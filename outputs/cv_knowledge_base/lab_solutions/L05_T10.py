"""Lab 05 Task 10: Design a Segmentation System for an Unknown Image

Run: python L05_T10.py <image>      (tested on colourful objects on a plain background, e.g. sweets)

Approach - three methods on the same image, each judged by the same measure:
1. Otsu thresholding (grayscale): assumes two intensity classes (objects vs background).
2. HSV colour thresholding: background = low saturation; objects = saturated pixels (S > 60).
3. Marker-based watershed on the colour mask: separates touching objects.
For every method the script counts objects (blobs > 0.1% of the image) and measures how much of the
other methods' agreement it covers; the comparison figure is Original | Method 1 | Method 2 | Method 3.

Answers (for each method):
- Otsu: assumes a two-peak gray histogram. Finds bright/dark objects well; misses objects whose gray value
  is close to the background (light colours: yellow, pink) and is affected by shadows/highlights. Key
  parameter: none to tune - the preprocessing (blur) and the inversion choice.
- Colour (HSV): assumes the objects differ from the background in saturation/hue, not brightness. Finds
  every coloured object including light ones; mis-segments grey/white objects and strong highlights (low S).
  Key parameter: the saturation threshold.
- Watershed: assumes objects are blob-shaped with one distance peak each. Correctly separates touching
  objects into individual regions; can over-split irregular shapes. Key parameter: the distance-transform
  threshold for the sure foreground.
- Conclusion: for colourful objects on a plain, unsaturated background, colour thresholding gives the
  most meaningful mask (the property that separates objects is saturation, not brightness), and watershed
  on top of it gives the correct object count when objects touch. The printed counts show this.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

SAT_MIN = 60
FG_FRACTION = 0.45


def blobs(mask, min_frac=0.001):
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    return int((stats[1:, cv2.CC_STAT_AREA] > min_frac * mask.size).sum())


path = sys.argv[1] if len(sys.argv) > 1 else 'objects.png'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
k = np.ones((3, 3), np.uint8)

# Method 1: Otsu
border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
inv = border.mean() > gray.mean()
t, otsu = cv2.threshold(gray, 0, 255, (cv2.THRESH_BINARY_INV if inv else cv2.THRESH_BINARY) + cv2.THRESH_OTSU)
otsu = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, k, iterations=2)

# Method 2: HSV colour (saturation)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
color = cv2.inRange(hsv, (0, SAT_MIN, 40), (179, 255, 255))
color = cv2.morphologyEx(cv2.morphologyEx(color, cv2.MORPH_OPEN, k, iterations=2), cv2.MORPH_CLOSE, k, iterations=2)

# Method 3: watershed on the colour mask
sure_bg = cv2.dilate(color, k, iterations=3)
dist = cv2.distanceTransform(color, cv2.DIST_L2, 5)
sure_fg = np.uint8(dist > FG_FRACTION * dist.max()) * 255
n_mark, markers = cv2.connectedComponents(sure_fg)
markers = markers + 1
markers[cv2.subtract(sure_bg, sure_fg) == 255] = 0
markers = cv2.watershed(img, markers)
ws = img.copy()
ws[markers == -1] = (0, 0, 255)
ws_regions = len(set(np.unique(markers)) - {-1, 1})

agree = (otsu > 0) & (color > 0)
print(f'{"method":<22}{"objects":>8}{"area %":>8}{"covers agreed %":>17}')
for name, m, cnt in [('Otsu (T=%d)' % t, otsu, blobs(otsu)), ('HSV colour (S>%d)' % SAT_MIN, color, blobs(color)),
                     ('Watershed', np.uint8(markers > 1) * 255, ws_regions)]:
    cov = 100 * (agree & (m > 0)).sum() / max(agree.sum(), 1)
    print(f'{name:<22}{cnt:>8}{100 * (m > 0).mean():>8.1f}{cov:>17.1f}')
print(f'Only colour finds {100 * ((color > 0) & (otsu == 0)).sum() / max((color > 0).sum(), 1):.1f}% of its pixels '
      f'(objects Otsu misses); only Otsu finds {100 * ((otsu > 0) & (color == 0)).sum() / max((otsu > 0).sum(), 1):.1f}% of its pixels')

panels = [(img, 'Original'), (otsu, f'Method 1: Otsu (T={t:.0f})'), (color, f'Method 2: HSV colour (S>{SAT_MIN})'),
          (ws, f'Method 3: watershed ({ws_regions} regions)')]
fig, axes = plt.subplots(1, 4, figsize=(22, 5.5))
for ax, (im, ttl) in zip(axes, panels):
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im.ndim == 3 else im, cmap='gray'); ax.set_title(ttl, fontsize=12); ax.axis('off')
plt.tight_layout()
plt.savefig('L05-T10_result.png', dpi=100, bbox_inches='tight')
plt.show()
