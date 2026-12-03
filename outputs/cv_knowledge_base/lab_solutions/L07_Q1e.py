"""Lab 07 Q1(e): Correct the Perspective of a Tilted Image with a Homography

Run: python L07_Q1e.py <tilted photo> [flat reference photo]
     python L07_Q1e.py <tilted photo> x1 y1 x2 y2 x3 y3 x4 y4     (corners TL TR BR BL of the book/page)

Approach:
1. Find 4 corners of the slanted flat object (book cover, page, poster), in the order top-left,
   top-right, bottom-right, bottom-left:
   - given on the command line (read them with an image viewer or plt.ginput(4)), or
   - automatically: the largest convex 4-sided contour (Canny + approxPolyDP), or
   - when a second, head-on photo of the same object is given: SIFT matches + RANSAC homography
     (the most accurate, used for the test pair).
2. Destination = a rectangle whose width/height are the average lengths of opposite sides.
3. H = cv2.getPerspectiveTransform(src, dst) (3x3, 8 degrees of freedom) and
   cv2.warpPerspective(image, H, (W, H)) make the object look flat and front-facing.

Observations:
- After the warp, opposite sides are parallel and right angles are right angles again; text and
  patterns have even spacing. Areas far from the camera are blurrier (they had fewer pixels).
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt


def order(pts):
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]])


def largest_quad(img):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(g, 50, 150), None)
    best, best_area = None, 0.15 * img.shape[0] * img.shape[1]
    for c in cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        a = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(a) == 4 and cv2.isContourConvex(a) and cv2.contourArea(a) > best_area:
            best, best_area = a, cv2.contourArea(a)
    return None if best is None else order(best)


def quad_from_reference(img, ref):
    sift = cv2.SIFT_create()
    k1, d1 = sift.detectAndCompute(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), None)
    k2, d2 = sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
    good = [m for m, n in cv2.BFMatcher().knnMatch(d1, d2, k=2) if m.distance < 0.75 * n.distance]
    if len(good) < 10:
        return None, len(good), 0
    H, mask = cv2.findHomography(np.float32([k1[m.queryIdx].pt for m in good]),
                                 np.float32([k2[m.trainIdx].pt for m in good]), cv2.RANSAC, 4.0)
    h, w = ref.shape[:2]
    quad = cv2.perspectiveTransform(np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])[None], H)[0]
    return quad, len(good), int(mask.sum())


path = sys.argv[1] if len(sys.argv) > 1 else 'tilted_book.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
h, w = img.shape[:2]
if len(sys.argv) >= 10:
    src, how = order(np.float32(sys.argv[2:10])), 'corners from the command line'
elif len(sys.argv) == 3:
    ref = cv2.imread(sys.argv[2])
    if ref is None:
        print(f'Error: could not load {sys.argv[2]}')
        sys.exit(1)
    src, n_good, n_in = quad_from_reference(img, ref)
    how = f'SIFT + RANSAC with the head-on reference ({n_good} matches, {n_in} inliers)'
    if src is None:
        src, how = largest_quad(img), 'largest 4-sided contour'
else:
    src, how = largest_quad(img), 'largest 4-sided contour'
if src is None:
    src = np.float32([[0.15 * w, 0.1 * h], [0.85 * w, 0.2 * h], [0.85 * w, 0.8 * h], [0.15 * w, 0.9 * h]])
    how = 'no quadrilateral found: default corners from image fractions (pass your own corners)'

W = int((np.linalg.norm(src[1] - src[0]) + np.linalg.norm(src[2] - src[3])) / 2)
Hh = int((np.linalg.norm(src[3] - src[0]) + np.linalg.norm(src[2] - src[1])) / 2)
dst = np.float32([[0, 0], [W - 1, 0], [W - 1, Hh - 1], [0, Hh - 1]])
H = cv2.getPerspectiveTransform(np.float32(src), dst)
flat = cv2.warpPerspective(img, H, (W, Hh))
np.set_printoptions(precision=5, suppress=True)
print(f'Corners ({how}):\n{np.round(src, 1)}')
print(f'Output rectangle {W}x{Hh}\nHomography H:\n{H}')

shown = img.copy()
cv2.polylines(shown, [np.int32(src)], True, (0, 0, 255), 3)
panels = [(shown, 'Tilted photo + detected corners'), (flat, 'Perspective corrected (homography)')]
if len(sys.argv) == 3 and 'ref' in dir():
    panels.append((ref, 'Head-on reference (for comparison)'))
fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 6))
for ax, (im, t) in zip(axes, panels):
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_title(t); ax.axis('off')
plt.tight_layout()
plt.savefig('L07-Q1e_result.png', dpi=110, bbox_inches='tight')
plt.show()
