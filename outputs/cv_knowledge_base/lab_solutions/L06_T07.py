"""Lab 06 Task 7: Coins Detection and Counting (Hough Circle Transform)

Run: python L06_T07.py <coins image> [<coins image 2> ...]

Approach (per image):
1. Grayscale + median blur 5 (removes texture inside the coins that would create false circle votes).
2. Coin size is unknown, so the radius range is derived from the image: the typical object radius is
   estimated from the distance transform of the Otsu foreground (its peaks are the coin radii), then
   minRadius = 0.6 r, maxRadius = 1.4 r, minDist = 1.5 r (two coin centres cannot be closer).
   Without a usable estimate the range is 2%-15% of the shorter image side.
3. cv2.HoughCircles(HOUGH_GRADIENT, dp=1.2, param1=100 (Canny high), param2=25 (accumulator votes)).
4. Draw each circle and its centre, number them, print the count and the radius of every coin; the
   radius histogram shows the coin sizes (different denominations).

Observations:
- param2 controls false circles: lower finds more (including false ones), higher misses weak coins.
- Touching coins are still separated because each centre gets its own votes (unlike thresholding).
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

PARAM1, PARAM2 = 100, 25        # param2: accumulator votes; lower = more (and more false) circles


def radius_estimate(gray):
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    flag = cv2.THRESH_BINARY_INV if border.mean() > gray.mean() else cv2.THRESH_BINARY
    fg = cv2.threshold(gray, 0, 255, flag + cv2.THRESH_OTSU)[1]
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=2)
    dist = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
    peaks = (dist == cv2.dilate(dist, np.ones((15, 15), np.uint8))) & (dist > 0.5 * dist.max())
    vals = dist[peaks]
    return float(np.median(vals)) if len(vals) else None


def count(img):
    gray = cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 5)
    r = radius_estimate(gray)
    side = min(gray.shape)
    if r is None or not 0.01 * side < r < 0.3 * side:
        rmin, rmax, mind = int(0.02 * side), int(0.15 * side), int(0.04 * side)
    else:
        rmin, rmax, mind = int(0.6 * r), int(1.4 * r), int(1.5 * r)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=mind, param1=PARAM1, param2=PARAM2,
                               minRadius=rmin, maxRadius=rmax)
    circles = np.empty((0, 3), int) if circles is None else np.round(circles[0]).astype(int)
    out = img.copy()
    for i, (x, y, rr) in enumerate(circles, 1):
        cv2.circle(out, (x, y), rr, (0, 255, 0), 3)
        cv2.circle(out, (x, y), 3, (0, 0, 255), -1)
        cv2.putText(out, str(i), (x - 10, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(out, f'Coins: {len(circles)}', (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    return gray, out, circles, (rmin, rmax, mind)


paths = sys.argv[1:] or ['coins.jpg']
rows = []
for p in paths:
    img = cv2.imread(p)
    if img is None:
        print(f'Error: could not load {p}')
        sys.exit(1)
    gray, out, circles, (rmin, rmax, mind) = count(img)
    print(f'{p}: radius range {rmin}-{rmax}px, minDist {mind}px -> {len(circles)} coins')
    if len(circles):
        print('   radii:', sorted(int(c[2]) for c in circles))
    rows.append((img, gray, out, circles))

fig, axes = plt.subplots(len(rows), 3, figsize=(18, 5.5 * len(rows)), squeeze=False)
for r, (img, gray, out, circles) in enumerate(rows):
    axes[r, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); axes[r, 0].set_title('Original')
    axes[r, 1].imshow(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)); axes[r, 1].set_title(f'Hough circles: {len(circles)} coins')
    axes[r, 2].hist(circles[:, 2] if len(circles) else [], bins=10, color='goldenrod'); axes[r, 2].set_title('Coin radius (px)')
    axes[r, 0].axis('off'); axes[r, 1].axis('off')
plt.tight_layout()
plt.savefig('L06-T07_result.png', dpi=110, bbox_inches='tight')
plt.show()
