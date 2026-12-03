"""Lab 07 Q2: Perspective Correction (Unwarping)

Run: python L07_Q2.py <photo of a flat surface taken at an angle> [x1 y1 x2 y2 x3 y3 x4 y4]

Approach:
1. The manual's apply_perspective_transform(original_img, h_dim, w_dim, source_points, dest_points,
   title) is kept unchanged; only its INPUTS are changed for the inverse transformation:
   source_points = the 4 corners of the tilted surface in the photo, dest_points = a perfect rectangle.
2. Finding the tilted corners (top-left, top-right, bottom-right, bottom-left):
   - given on the command line (pick them by hand with plt.ginput(4)), or
   - a chessboard: the outer inner-corners from cv2.findChessboardCorners, or
   - the largest convex 4-sided contour (document, screen, painting), or
   - image-size fractions as a last resort.
3. Rectangle size: the average lengths of opposite sides (keeps the surface's aspect ratio).
4. The function computes M = getPerspectiveTransform(source, dest) and warpPerspective; the result is
   the surface as if photographed head-on. It is also checked: the mapped corners land on the rectangle.

Observations:
- In the manual the original corners were the source and a squeezed trapezoid the destination (it
  created a tilt). Swapping the roles - tilted quad as source, rectangle as destination - undoes it.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

PATTERNS = [(9, 6), (7, 6), (6, 9), (7, 7), (8, 6)]      # chessboard inner-corner layouts to try


def apply_perspective_transform(original_img, h_dim, w_dim, source_points, dest_points, title):
    """The Lab 07 manual function (displays with matplotlib instead of only saving)."""
    M = cv2.getPerspectiveTransform(source_points, dest_points)
    img_transformed = cv2.warpPerspective(original_img, M, (w_dim, h_dim))
    cv2.imwrite('transformed_image.jpg', img_transformed)
    print('---', title, '---')
    print('Homography Matrix (M):\n', np.round(M, 5))
    print("Transformed image saved as 'transformed_image.jpg'")
    return M, img_transformed


def order(pts):
    pts = np.asarray(pts, np.float32).reshape(-1, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]])


def tilted_corners(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    for pat in PATTERNS:
        ok, c = cv2.findChessboardCorners(gray, pat, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            c = c.reshape(pat[1], pat[0], 2)
            return order([c[0, 0], c[0, -1], c[-1, -1], c[-1, 0]]), f'chessboard {pat} outer corners'
    edges = cv2.dilate(cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150), None)
    best, area = None, 0.15 * gray.size
    for cnt in cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        a = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
        if len(a) == 4 and cv2.isContourConvex(a) and cv2.contourArea(a) > area:
            best, area = a, cv2.contourArea(a)
    if best is not None:
        return order(best), 'largest 4-sided contour'
    h, w = gray.shape
    return np.float32([[0.2 * w, 0.25 * h], [0.8 * w, 0.25 * h], [w - 1, h - 1], [0, h - 1]]), 'image fractions (default)'


path = sys.argv[1] if len(sys.argv) > 1 else 'tilted_document.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
if len(sys.argv) >= 10:
    pts_tilted, how = order(np.float32(sys.argv[2:10])), 'command line'
else:
    pts_tilted, how = tilted_corners(img)
W = int((np.linalg.norm(pts_tilted[1] - pts_tilted[0]) + np.linalg.norm(pts_tilted[2] - pts_tilted[3])) / 2)
H = int((np.linalg.norm(pts_tilted[3] - pts_tilted[0]) + np.linalg.norm(pts_tilted[2] - pts_tilted[1])) / 2)
pts_rect = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
print(f'Tilted corners from {how}:\n{np.round(pts_tilted, 1)}\nDestination rectangle {W}x{H}')

M, unwarped = apply_perspective_transform(img, H, W, pts_tilted, pts_rect, 'Unwarped (inverse perspective)')
mapped = cv2.perspectiveTransform(pts_tilted[None], M)[0]
print('Corners after the transform:', np.round(mapped, 2).tolist(), '-> on the rectangle:', np.allclose(mapped, pts_rect, atol=0.5))

shown = img.copy()
cv2.polylines(shown, [np.int32(pts_tilted)], True, (0, 0, 255), 3)
for i, p in enumerate(pts_tilted.astype(int)):
    cv2.circle(shown, tuple(p), 8, (0, 255, 0), -1)
    cv2.putText(shown, ['TL', 'TR', 'BR', 'BL'][i], tuple(p + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
axes[0].imshow(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB)); axes[0].set_title('Tilted view (source points)')
axes[1].imshow(cv2.cvtColor(unwarped, cv2.COLOR_BGR2RGB)); axes[1].set_title('Unwarped head-on view (destination rectangle)')
for ax in axes:
    ax.axis('off')
plt.tight_layout()
plt.savefig('L07-Q2_result.png', dpi=110, bbox_inches='tight')
plt.show()
