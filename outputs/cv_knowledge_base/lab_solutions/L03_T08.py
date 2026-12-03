"""Lab 03 Task 8: The Sidewalk Illusion (Projective - Perspective)

Run: python L03_T08.py <photo of the art> [x1 y1 x2 y2 x3 y3 x4 y4]

Approach:
1. Pick the 4 corners of the art that should form a perfect square, in the order top-left, top-right,
   bottom-right, bottom-left. Give them on the command line (read them off with any image viewer or with
   plt.ginput(4)). Without them the script finds the largest 4-sided contour, or falls back to a
   trapezoid from image-size fractions (far edge narrower than the near edge).
2. A projective matrix H (3x3, 8 unknowns) maps those 4 points to the corners of a square; each point gives
   2 equations, so 4 points fix H. We solve the 8x8 system ourselves and compare with
   cv2.getPerspectiveTransform.
3. cv2.warpPerspective(image, H, (side, side)) produces the top-down bird's-eye view.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

SIDE = 500        # output square size in pixels


def order(pts):
    pts = np.asarray(pts, np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]])


def find_quad(img):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(g, 50, 150), None)
    best = None
    for c in cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        area = cv2.contourArea(approx)
        if len(approx) == 4 and cv2.isContourConvex(approx) and area > 0.1 * img.shape[0] * img.shape[1]:
            if best is None or area > cv2.contourArea(best):
                best = approx
    return None if best is None else order(best.reshape(4, 2))


def solve_homography(src, dst):
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        b += [u, v]
    h = np.linalg.solve(np.array(A, float), np.array(b, float))
    return np.append(h, 1).reshape(3, 3)


path = sys.argv[1] if len(sys.argv) > 1 else 'chalk_art.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
h, w = img.shape[:2]

if len(sys.argv) >= 10:
    src, how = order(np.array(sys.argv[2:10], float).reshape(4, 2)), 'given on the command line'
else:
    src, how = find_quad(img), 'largest 4-sided contour'
    if src is None:
        src, how = np.float32([[0.3 * w, 0.25 * h], [0.7 * w, 0.25 * h], [0.95 * w, 0.95 * h], [0.05 * w, 0.95 * h]]), \
                   'trapezoid from image-size fractions (pass your own corners for real art)'
dst = np.float32([[0, 0], [SIDE - 1, 0], [SIDE - 1, SIDE - 1], [0, SIDE - 1]])

H = solve_homography(src, dst)
print(f'Corners ({how}):\n{np.round(src, 1)}')
print('Perspective matrix H (own 8x8 solve):\n', np.round(H, 5))
print('Same as cv2.getPerspectiveTransform:', np.allclose(H, cv2.getPerspectiveTransform(src, dst), atol=1e-6))
top, bottom = np.linalg.norm(src[1] - src[0]), np.linalg.norm(src[2] - src[3])
print(f'Far edge {top:.0f}px vs near edge {bottom:.0f}px in the photo -> both {SIDE}px in the bird\'s-eye view')
birdseye = cv2.warpPerspective(img, H, (SIDE, SIDE))

shown = img.copy()
cv2.polylines(shown, [src.astype(np.int32)], True, (0, 0, 255), 3)
for i, p in enumerate(src.astype(int)):
    cv2.putText(shown, str(i + 1), tuple(p), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
axes[0].imshow(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB)); axes[0].set_title('Photo with the 4 chosen corners')
axes[1].imshow(cv2.cvtColor(birdseye, cv2.COLOR_BGR2RGB)); axes[1].set_title("Top-down bird's-eye view (square)")
for ax in axes:
    ax.axis('off')
plt.tight_layout()
plt.savefig('L03-T08_result.png', dpi=110, bbox_inches='tight')
plt.show()
