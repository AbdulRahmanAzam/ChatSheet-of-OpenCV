"""Lab 06 Task 6: Lane Detection Using the Hough Line Transform

Run: python L06_T06.py <road image> [<road image 2> ...]

Approach (per image):
1. Grayscale, Gaussian blur 5x5, Canny (50, 150).
2. Region of interest: a trapezoid covering the road in front of the car (bottom of the image up to
   60% of the height) - fillPoly mask + bitwise_and, so trees, sky and cars outside are ignored.
3. cv2.HoughLinesP(rho=2, theta=1 deg, threshold=40, minLineLength=30, maxLineGap=100).
4. Split segments by slope: negative slope on the left half = left lane, positive slope on the right
   half = right lane; near-horizontal segments (|slope| < 0.4) are rejected.
5. Average each side with a least-squares fit x = a*y + b (weighted by segment length) and draw one
   solid line per lane from the bottom of the image to the ROI top; the lane area is shaded.

Observations:
- Dashed markings work because maxLineGap joins the dashes; curved lanes are only approximated by a
  straight line, and shadows/cracks with lane-like slopes can disturb the average.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

TOP = 0.6            # ROI top as a fraction of the height
MIN_SLOPE = 0.4


def detect(img):
    h, w = img.shape[:2]
    edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0), 50, 150)
    roi = np.zeros_like(edges)
    poly = np.int32([[(0, h), (int(0.45 * w), int(TOP * h)), (int(0.55 * w), int(TOP * h)), (w, h)]])
    cv2.fillPoly(roi, poly, 255)
    masked = cv2.bitwise_and(edges, roi)
    lines = cv2.HoughLinesP(masked, 2, np.pi / 180, 40, minLineLength=30, maxLineGap=100)
    raw = img.copy()
    sides = {'left': [], 'right': []}
    for x1, y1, x2, y2 in ([] if lines is None else lines.reshape(-1, 4)):
        cv2.line(raw, (x1, y1), (x2, y2), (0, 0, 255), 2)
        if x2 == x1:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) < MIN_SLOPE:
            continue
        length = np.hypot(x2 - x1, y2 - y1)
        if slope < 0 and max(x1, x2) < 0.6 * w:
            sides['left'].append((x1, y1, x2, y2, length))
        elif slope > 0 and min(x1, x2) > 0.4 * w:
            sides['right'].append((x1, y1, x2, y2, length))
    out = img.copy()
    fits = {}
    for name, segs in sides.items():
        if not segs:
            continue
        s = np.array(segs, float)
        ys, xs = np.r_[s[:, 1], s[:, 3]], np.r_[s[:, 0], s[:, 2]]
        a, b = np.polyfit(ys, xs, 1, w=np.r_[s[:, 4], s[:, 4]])
        yb, yt = h - 1, int(TOP * h)
        fits[name] = ((int(a * yb + b), yb), (int(a * yt + b), yt))
    if len(fits) == 2:
        lane = np.int32([fits['left'][0], fits['left'][1], fits['right'][1], fits['right'][0]])
        shade = out.copy()
        cv2.fillPoly(shade, [lane], (0, 255, 0))
        out = cv2.addWeighted(shade, 0.3, out, 0.7, 0)
    for p, q in fits.values():
        cv2.line(out, p, q, (0, 0, 255), 8)
    cv2.polylines(masked, poly, True, 128, 2)
    return edges, masked, raw, out, (0 if lines is None else len(lines)), {k: len(v) for k, v in sides.items()}, fits


paths = sys.argv[1:] or ['road.jpg']
rows = []
for p in paths:
    img = cv2.imread(p)
    if img is None:
        print(f'Error: could not load {p}')
        sys.exit(1)
    edges, masked, raw, out, n, counts, fits = detect(img)
    print(f'{p}: {n} Hough segments; left {counts["left"]}, right {counts["right"]}; lanes drawn: {sorted(fits)}')
    for k, (pb, pt) in fits.items():
        print(f'   {k} lane from {pb} to {pt}')
    rows.append((edges, masked, raw, out))

fig, axes = plt.subplots(len(rows), 4, figsize=(22, 4.5 * len(rows)), squeeze=False)
for r, ims in enumerate(rows):
    for c, (im, t) in enumerate(zip(ims, ['Canny edges', 'Edges inside the road ROI', 'Raw Hough segments', 'Detected lanes'])):
        axes[r, c].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im.ndim == 3 else im, cmap='gray')
        axes[r, c].set_title(t); axes[r, c].axis('off')
plt.tight_layout()
plt.savefig('L06-T06_result.png', dpi=110, bbox_inches='tight')
plt.show()
