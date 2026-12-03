"""Lab 05 Task 4: Sorting Objects by Color

Run: python L05_T04.py <image> [red|yellow|green|blue|orange]   (default target: yellow, as in the sheet)

Approach:
1. Load in colour and convert BGR -> HSV (hue separates colours independently of brightness).
2. Two ranges for the target colour (OpenCV hue is 0-179):
   - too restrictive: narrow hue band and very high S and V (only the brightest, most saturated pixels);
   - final: wider hue band, S >= 90, V >= 60, then a morphological close (fills highlights/holes) and
     removal of small blobs.
   Red wraps around the hue circle, so red uses two bands (0-10 and 170-179) combined with OR.
3. cv2.inRange -> binary mask; cv2.bitwise_and(image, image, mask=mask) extracts the object.
4. Print pixel counts and number of objects for both masks.

Answers:
- Why the restrictive mask fails: an object is not one colour. Its shaded side has lower V, highlights
  have low S, and the hue varies a little across the surface (and for red, it crosses 179 -> 0). A narrow
  range keeps only a few bright patches, so the mask is broken and objects are partly or completely missed.
  Widening H a little and lowering the S/V minimums captures the whole object while the hue still rejects
  the background.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

#            (restrictive ranges)                         (final ranges)
RANGES = {
    'yellow': ([((25, 200, 200), (30, 255, 255))],          [((18, 90, 60), (35, 255, 255))]),
    'red':    ([((175, 230, 220), (179, 255, 255))],        [((0, 90, 60), (10, 255, 255)), ((165, 90, 60), (179, 255, 255))]),
    'orange': ([((12, 230, 220), (15, 255, 255))],          [((8, 90, 60), (22, 255, 255))]),
    'green':  ([((58, 220, 200), (62, 255, 255))],          [((40, 70, 50), (85, 255, 255))]),
    'blue':   ([((110, 230, 200), (115, 255, 255))],        [((95, 80, 50), (130, 255, 255))]),
}
MIN_BLOB = 400       # px; smaller pieces are noise


def mask_for(hsv, ranges):
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        m |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    return m


def clean(mask):
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = np.isin(labels, [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= MIN_BLOB])
    return np.uint8(keep) * 255


def objects(mask):
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    return int((stats[1:, cv2.CC_STAT_AREA] >= MIN_BLOB).sum())


path = sys.argv[1] if len(sys.argv) > 1 else 'yellow_car.jpg'
target = (sys.argv[2] if len(sys.argv) > 2 else 'yellow').lower()
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
if target not in RANGES:
    print(f'Unknown colour {target}; choose from {list(RANGES)}')
    sys.exit(1)
# If the default yellow finds almost nothing, report the dominant saturated hue to help choose TARGET.
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
narrow_ranges, final_ranges = RANGES[target]
restrictive = mask_for(hsv, narrow_ranges)
final = clean(mask_for(hsv, final_ranges))
if (final > 0).mean() < 0.005 and len(sys.argv) <= 2:
    sat = hsv[..., 1] > 120
    dom = int(np.bincount(hsv[..., 0][sat], minlength=180).argmax()) if sat.any() else -1
    guess = 'red' if dom < 8 or dom > 165 else 'orange' if dom < 18 else 'yellow' if dom < 35 else 'green' if dom < 85 else 'blue'
    print(f'Almost no {target} pixels; the most common saturated hue is {dom} -> using target "{guess}"')
    target = guess
    narrow_ranges, final_ranges = RANGES[target]
    restrictive, final = mask_for(hsv, narrow_ranges), clean(mask_for(hsv, final_ranges))

print(f'Target colour: {target}')
print(f'Restrictive ranges {narrow_ranges}: {int((restrictive > 0).sum())} px, {objects(restrictive)} objects')
print(f'Final ranges {final_ranges} + close/open + blobs >= {MIN_BLOB}px: {int((final > 0).sum())} px, {objects(final)} objects')

panels = [(img, 'Original'), (restrictive, 'Too restrictive mask'), (cv2.bitwise_and(img, img, mask=restrictive), 'Restrictive extraction'),
          (final, 'Final mask'), (cv2.bitwise_and(img, img, mask=final), f'Extracted {target} object(s)')]
fig, axes = plt.subplots(1, 5, figsize=(24, 5))
for ax, (im, t) in zip(axes, panels):
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im.ndim == 3 else im, cmap='gray'); ax.set_title(t, fontsize=12); ax.axis('off')
plt.tight_layout()
plt.savefig('L05-T04_result.png', dpi=100, bbox_inches='tight')
plt.show()
