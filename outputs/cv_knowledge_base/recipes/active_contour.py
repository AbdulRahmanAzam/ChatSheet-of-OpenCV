"""Active contour (snake) segmentation, greedy algorithm in NumPy

Asks: active contour snake segmentation of an object; snakes active contour model; fit a contour to an object boundary
Run: python active_contour.py <image> [cx cy radius]      (default: circle around the image centre)

How it works: a snake is a closed list of points that moves to minimise
E = alpha * continuity (even spacing) + beta * curvature (smoothness) - gamma * edge strength.
Greedy version (Williams & Shah): each iteration every point moves to the best pixel in its 5x5
neighbourhood, with each term normalised inside that neighbourhood. A small inward
'balloon' force shrinks it until it sits on a strong edge, so start it around the object. (skimage.segmentation.active_contour does the same
with a smoother solver.)
"""
import sys
import cv2
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
lab = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2LAB), (7, 7), 0).astype(np.float64)
# colour edges: strongest gradient over the L, a, b channels (red on green has little grey contrast)
edge = np.max([np.hypot(cv2.Sobel(c, cv2.CV_64F, 1, 0), cv2.Sobel(c, cv2.CV_64F, 0, 1)) for c in cv2.split(lab)], 0)
gray = lab[:, :, 0]
edge = cv2.GaussianBlur(edge / edge.max(), (0, 0), 3)
h, w = gray.shape
if len(sys.argv) >= 5:
    cx, cy, r = map(float, sys.argv[2:5])
else:
    cx, cy, r = w / 2, h / 2, 0.48 * min(h, w)
n = 80
t = np.linspace(0, 2 * np.pi, n, endpoint=False)
pts = np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1)
start = pts.copy()
alpha, beta, gamma, delta = 1.0, 1.0, 1.2, 0.6     # delta: inward 'balloon' push
offs = np.array([(dx, dy) for dx in range(-2, 3) for dy in range(-2, 3)], float)
for it in range(300):
    moved = 0
    mean_d = np.mean(np.linalg.norm(np.roll(pts, -1, 0) - pts, axis=1))
    for i in range(n):
        prev, nxt = pts[i - 1], pts[(i + 1) % n]
        cand = pts[i] + offs                                    # 25 candidate positions
        xs = np.clip(cand[:, 0], 0, w - 1).astype(int)
        ys = np.clip(cand[:, 1], 0, h - 1).astype(int)
        cont = (mean_d - np.linalg.norm(cand - prev, axis=1)) ** 2
        curv = np.sum((prev - 2 * cand + nxt) ** 2, axis=1)
        e_img = edge[ys, xs]
        centre = pts.mean(0)
        ball = np.linalg.norm(cand - centre, axis=1)            # smaller = moved inward
        ball = (ball - ball.min()) / (ball.max() - ball.min() + 1e-9)
        strong = edge[int(np.clip(pts[i][1], 0, h - 1)), int(np.clip(pts[i][0], 0, w - 1))] > 0.3
        # Williams-Shah: normalise every term inside the neighbourhood so no term dominates
        cont /= cont.max() + 1e-9
        curv /= curv.max() + 1e-9
        e_img = (e_img - e_img.min()) / (e_img.max() - e_img.min() + 1e-9)
        best = cand[np.argmin(alpha * cont + beta * curv - gamma * e_img + (0 if strong else delta) * ball)]
        moved += not np.array_equal(best, pts[i])
        pts[i] = best
    if moved < 2:
        break
area0 = cv2.contourArea(start.astype(np.float32))
area = cv2.contourArea(pts.astype(np.float32))
print(f'converged after {it + 1} iterations; contour area {area0:.0f} -> {area:.0f} px; '
      f'mean edge strength on snake {np.mean([edge[int(y), int(x)] for x, y in pts]):.2f}')
out = img.copy()
cv2.polylines(out, [start.astype(np.int32)], True, (255, 0, 0), 1)
cv2.polylines(out, [pts.astype(np.int32)], True, (0, 0, 255), 2)
cv2.imwrite('active_contour.jpg', out)
