"""Lab 05 Task 8: Tuning Watershed for Difficult Object Separation

Run: python L05_T08.py <coins image>

Approach:
1. The Task 7 watershed pipeline, unchanged, run with four distance-transform thresholds:
   sure foreground = dist > f * max(dist), f in (0.2, 0.4, 0.6, 0.8).
2. For each experiment record: threshold, foreground markers (connected components of the sure
   foreground), separated regions after watershed, and a visual-quality note:
   - markers < most common count -> touching coins share a marker -> merged;
   - tiny markers (< 1% of the median marker) -> extra regions -> over-split;
   - otherwise good.
3. Table + 4 result images; the meaningful range is the set of f values whose region count is stable.

Answers:
- Low f (0.2): the sure foreground is almost the whole coin, so touching coins stay connected and share
  one marker -> merged regions.
- High f (0.8): only the very centres survive; small or irregular coins lose their marker entirely
  (missed), or a coin with two distance peaks gets two markers (split).
- Meaningful range: the values where the region count stops changing (printed by the script; for the
  OpenCV coins image about 0.5-0.7);
  watershed is only as good as its markers.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

FRACTIONS = (0.2, 0.4, 0.6, 0.8)


def watershed(img, f):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    flag = cv2.THRESH_BINARY_INV if border.mean() > gray.mean() else cv2.THRESH_BINARY
    _, th = cv2.threshold(gray, 0, 255, flag + cv2.THRESH_OTSU)
    k = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(th, cv2.MORPH_OPEN, k, iterations=2)
    sure_bg = cv2.dilate(opening, k, iterations=3)
    dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    sure_fg = np.uint8(dist > f * dist.max()) * 255
    unknown = cv2.subtract(sure_bg, sure_fg)
    n, markers, stats, _ = cv2.connectedComponentsWithStats(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(img, markers.astype(np.int32))
    out = img.copy()
    out[markers == -1] = (0, 0, 255)
    return n - 1, len(set(np.unique(markers)) - {-1, 1}), stats[1:, cv2.CC_STAT_AREA], out


path = sys.argv[1] if len(sys.argv) > 1 else 'coins.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)

runs = {f: watershed(img, f) for f in FRACTIONS}
counts = [r[1] for r in runs.values()]
typical = max(set(counts), key=counts.count)
print(f'{"Exp":<5}{"Distance threshold":<20}{"Foreground markers":>19}{"Regions":>9}   Observed result')
for i, (f, (nm, nr, areas, _)) in enumerate(runs.items(), 1):
    tiny = int((areas < 0.01 * np.median(areas)).sum()) if len(areas) else 0
    note = ('merged: touching objects share a marker' if nr < typical else
            f'over-split: {tiny} tiny extra marker(s)' if tiny else
            'more regions than the other runs: check for splits' if nr > typical else 'good: one region per object')
    print(f'{i:<5}{f"{f:.1f} x max":<20}{nm:>19}{nr:>9}   {note}')
stable = [f for f in FRACTIONS if runs[f][1] == typical]
print(f'Most meaningful range: f = {min(stable):.1f} .. {max(stable):.1f} (region count stable at {typical})')

fig, axes = plt.subplots(1, 4, figsize=(22, 5.5))
for ax, (f, (nm, nr, _, out)) in zip(axes, runs.items()):
    ax.imshow(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)); ax.set_title(f'dist > {f} max: {nm} markers, {nr} regions'); ax.axis('off')
plt.tight_layout()
plt.savefig('L05-T08_result.png', dpi=100, bbox_inches='tight')
plt.show()
