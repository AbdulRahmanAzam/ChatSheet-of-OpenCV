"""Lab 06 Task 1: Computer Screen Detection in a Computer Lab (Hough Line Transform)

Run: python L06_T01.py <computer lab photo>

Approach:
1. Grayscale, Gaussian blur 5x5, Canny (50, 150).
2. cv2.HoughLinesP (rho 1, theta 1 degree, threshold 60, minLineLength 3% of the width, maxLineGap 10)
   gives line segments. Only near-horizontal (|angle| < 12 deg) and near-vertical (|angle - 90| < 12 deg)
   segments are kept, because screen borders are made of those two directions; they are drawn on a
   black "line map" (dilated 7x7).
3. Screen candidates: a lit screen is a bright, blue-tinted rectangle (V > 190 and B > R + 10); a
   switched-off screen is a very dark rectangle (V < 45). Morphological close/open turns each into one blob.
4. A candidate is accepted as a screen only when the Hough line map supports its rectangle: at least
   MIN_SIDES of its 4 sides are covered >= 35% by Hough lines (searched within 8 px of the blob edge,
   because the lines lie on the bezel just outside the glass). Shape filters: screen-like aspect ratio
   0.7-1.9, filled rectangle (blob area / box area), size.
5. Status: lit candidates = ON, dark candidates = OFF (mean V printed).
6. Anomaly check for missing screens: screens on one row are roughly equally spaced; a gap between
   neighbours larger than 1.7 x the typical spacing is reported as a possibly missing screen (red).

Observations:
- Green boxes = screens ON, blue = OFF, red = gap where a screen is probably missing.
- Hough lines only find straight edges: screens hidden behind people, seen at a strong angle or with
  glare lose sides and are rejected; the table shows the side support of every accepted screen.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

ANGLE_TOL = 12          # degrees from horizontal / vertical still accepted
GAP_FACTOR = 1.7        # neighbour distance > GAP_FACTOR x median spacing = missing screen
MIN_SIDES = 2           # rectangle sides that must be confirmed by Hough lines (2 allows partial occlusion)


def hv_lines(edges, w):
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 60, minLineLength=int(0.03 * w), maxLineGap=10)
    keep = []
    for x1, y1, x2, y2 in ([] if lines is None else lines.reshape(-1, 4)):
        a = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))) % 180
        if a < ANGLE_TOL or a > 180 - ANGLE_TOL or abs(a - 90) < ANGLE_TOL:
            keep.append((x1, y1, x2, y2))
    return (np.empty((0, 4), int) if lines is None else lines.reshape(-1, 4)), keep


def side_support(support, box, slack=8):
    """Fraction of each side (top, bottom, left, right) covered by Hough lines. The colour blob is the
    screen glass, the Hough lines are on the bezel a few pixels outside, so each side is searched within
    +/- slack pixels and the best row/column is used."""
    x, y, bw, bh = box
    x2, y2 = x + bw - 1, y + bh - 1
    H, W = support.shape
    rows = lambda yc: max(np.mean(support[min(max(r, 0), H - 1), x:x2] > 0) for r in range(yc - slack, yc + slack + 1))
    cols = lambda xc: max(np.mean(support[y:y2, min(max(c, 0), W - 1)] > 0) for c in range(xc - slack, xc + slack + 1))
    return [float(rows(y)), float(rows(y2)), float(cols(x)), float(cols(x2))]


def candidates(img):
    b, g, r = [c.astype(int) for c in cv2.split(img)]
    v = np.maximum(np.maximum(b, g), r)
    h, w = v.shape
    found = []
    for state, m, min_fill in (('ON', (v > 190) & (b > r + 10), 0.6), ('OFF', v < 45, 0.85)):
        m = cv2.morphologyEx(np.uint8(m) * 255, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(m)
        for x, y, bw, bh, area in st[1:]:
            if area > 0.004 * h * w and bw * bh < 0.15 * h * w and 0.7 <= bw / bh <= 1.9 and area / (bw * bh) >= min_fill:
                found.append((state, (int(x), int(y), int(bw), int(bh))))
    return found


def missing_gaps(boxes):
    gaps = []
    rows = {}
    for b in boxes:                                   # group screens into rows by their centre height
        key = next((k for k in rows if abs(k - (b[1] + b[3] / 2)) < b[3] / 2), b[1] + b[3] / 2)
        rows.setdefault(key, []).append(b)
    for row in rows.values():
        row.sort(key=lambda b: b[0])
        if len(row) < 3:
            continue
        centres = [b[0] + b[2] / 2 for b in row]
        spacing = np.median(np.diff(centres))
        for a, b in zip(row, row[1:]):
            if (b[0] + b[2] / 2) - (a[0] + a[2] / 2) > GAP_FACTOR * spacing:
                gaps.append((a[0] + a[2], min(a[1], b[1]), b[0] - a[0] - a[2], max(a[3], b[3])))
    return gaps


path = sys.argv[1] if len(sys.argv) > 1 else 'computer_lab.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
h, w = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
all_lines, hv = hv_lines(edges, w)
canvas = np.zeros_like(gray)
for x1, y1, x2, y2 in hv:
    cv2.line(canvas, (x1, y1), (x2, y2), 255, 2)
lines_img = img.copy()
for x1, y1, x2, y2 in hv:
    cv2.line(lines_img, (x1, y1), (x2, y2), (0, 0, 255), 2)

support = cv2.dilate(canvas, np.ones((7, 7), np.uint8))
v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2]
out = img.copy()
boxes = []
cands = candidates(img)
print(f'Hough segments: {len(all_lines)}, horizontal/vertical kept: {len(hv)}, screen candidates: {len(cands)}')
print(f'{"screen":<8}{"x":>6}{"y":>6}{"w":>6}{"h":>6}{"mean V":>8}  sides(top,bottom,left,right)  status')
for state, (x, y, bw, bh) in cands:
    sides = side_support(support, (x, y, bw, bh))
    if sum(s_ >= 0.35 for s_ in sides) < MIN_SIDES:
        continue
    boxes.append((x, y, bw, bh))
    i = len(boxes)
    on = state == 'ON'
    mv = float(v[y + bh // 8:y + bh - bh // 8, x + bw // 8:x + bw - bw // 8].mean())
    col = (0, 255, 0) if on else (255, 0, 0)
    cv2.rectangle(out, (x, y), (x + bw, y + bh), col, 3)
    cv2.putText(out, f'{i} {state}', (x, max(15, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    print(f'{i:<8}{x:>6}{y:>6}{bw:>6}{bh:>6}{mv:>8.0f}  {" ".join(f"{s_:.2f}" for s_ in sides):<29} {state}')
print(f'Screens found: {len(boxes)} ({sum(1 for s_, _ in cands if s_ == "ON")} lit candidates, '
      f'{sum(1 for s_, _ in cands if s_ == "OFF")} dark candidates before the Hough check)')
gaps = missing_gaps(boxes)
for x, y, bw, bh in gaps:
    cv2.rectangle(out, (x, y), (x + bw, y + bh), (0, 0, 255), 2, cv2.LINE_4)
    cv2.putText(out, 'MISSING?', (x, y + bh // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
print(f'Anomalies (possible missing screens): {len(gaps)}')

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
for ax, im, t in zip(axes, [edges, lines_img, out], ['Canny edges', 'Horizontal/vertical Hough lines',
                                                    f'{len(boxes)} screens (green ON, blue OFF, red missing)']):
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im.ndim == 3 else im, cmap='gray'); ax.set_title(t); ax.axis('off')
plt.tight_layout()
plt.savefig('L06-T01_result.png', dpi=110, bbox_inches='tight')
plt.show()
