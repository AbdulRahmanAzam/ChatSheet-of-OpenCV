"""Lab 03 Task 9: The Stadium Panorama (Projective - Homography)

Run: python L03_T09.py <left camera image> <right camera image>

Approach:
1. Select 4 matching points found in both images. Instead of clicking them (plt.ginput(4) on each image
   works too), the script finds candidates with SIFT + Lowe's ratio test, keeps the ones consistent with
   one homography (RANSAC), and picks 4 that are spread out (one near each corner of the overlap), because
   4 points close together give an unstable homography.
2. H (3x3, 8 unknowns) maps right-camera points to left-camera points: each of the 4 pairs gives two
   equations, solved as an 8x8 linear system (cv2.getPerspectiveTransform gives the same matrix).
3. Warp the right image into the left camera's space on a canvas large enough for both (a translation is
   added so nothing has negative coordinates), then blend the overlap with feathered weights so the seam
   does not show.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

RATIO = 0.75


def four_spread_matches(left, right):
    sift = cv2.SIFT_create()
    k1, d1 = sift.detectAndCompute(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), None)
    k2, d2 = sift.detectAndCompute(cv2.cvtColor(right, cv2.COLOR_BGR2GRAY), None)
    good = [m for m, n in cv2.BFMatcher().knnMatch(d2, d1, k=2) if m.distance < RATIO * n.distance]
    if len(good) < 8:
        raise SystemExit(f'Only {len(good)} matches: the images do not overlap enough')
    pr = np.float32([k2[m.queryIdx].pt for m in good])
    pl = np.float32([k1[m.trainIdx].pt for m in good])
    _, inl = cv2.findHomography(pr, pl, cv2.RANSAC, 3.0)
    pr, pl = pr[inl.ravel() == 1], pl[inl.ravel() == 1]
    # one point per corner of the inliers' bounding box in the right image
    lo, hi = pr.min(0), pr.max(0)
    corners = [lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]]
    idx = [int(np.argmin(np.linalg.norm(pr - c, axis=1))) for c in corners]
    return pr[idx], pl[idx], len(good), len(pr)


def solve_homography(src, dst):
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        b += [u, v]
    return np.append(np.linalg.solve(np.array(A, float), np.array(b, float)), 1).reshape(3, 3)


def stitch(left, right, H):
    hl, wl = left.shape[:2]
    hr, wr = right.shape[:2]
    corners = cv2.perspectiveTransform(np.float32([[0, 0], [wr, 0], [wr, hr], [0, hr]])[None], H)[0]
    allc = np.vstack([corners, [[0, 0], [wl, 0], [wl, hl], [0, hl]]])
    x0, y0 = np.floor(allc.min(0)).astype(int)
    x1, y1 = np.ceil(allc.max(0)).astype(int)
    Tm = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
    size = (x1 - x0, y1 - y0)
    a = cv2.warpPerspective(left, Tm, size).astype(np.float32)
    b = cv2.warpPerspective(right, Tm @ H, size).astype(np.float32)
    # feathered weights: distance to each image's own border
    wa = cv2.distanceTransform(cv2.warpPerspective(np.full((hl, wl), 255, np.uint8), Tm, size), cv2.DIST_L2, 3)
    wb = cv2.distanceTransform(cv2.warpPerspective(np.full((hr, wr), 255, np.uint8), Tm @ H, size), cv2.DIST_L2, 3)
    tot = (wa + wb)[..., None]
    return np.uint8(np.clip((a * wa[..., None] + b * wb[..., None]) / np.maximum(tot, 1e-6), 0, 255))


lp = sys.argv[1] if len(sys.argv) > 1 else 'camera_left.jpg'
rp = sys.argv[2] if len(sys.argv) > 2 else 'camera_right.jpg'
left, right = cv2.imread(lp), cv2.imread(rp)
for p, im in [(lp, left), (rp, right)]:
    if im is None:
        print(f'Error: could not load {p}')
        sys.exit(1)

pr, pl, n_good, n_inl = four_spread_matches(left, right)
H = solve_homography(pr, pl)
print(f'{n_good} ratio-test matches, {n_inl} consistent (RANSAC); 4 chosen point pairs (right -> left):')
for a, b in zip(pr, pl):
    print(f'  ({a[0]:7.1f}, {a[1]:7.1f}) -> ({b[0]:7.1f}, {b[1]:7.1f})')
print('Homography H (from exactly these 4 pairs):\n', np.round(H, 5))
print('Same as cv2.getPerspectiveTransform:', np.allclose(H, cv2.getPerspectiveTransform(pr, pl), atol=1e-5))
pano = stitch(left, right, H)
print(f'Panorama size: {pano.shape[1]}x{pano.shape[0]}')

fig = plt.figure(figsize=(16, 9))
for i, (im, pts, t) in enumerate([(left, pl, 'Left camera (4 points)'), (right, pr, 'Right camera (4 points)')]):
    ax = fig.add_subplot(2, 2, i + 1)
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.scatter(pts[:, 0], pts[:, 1], c=['r', 'lime', 'cyan', 'yellow'], s=80)
    ax.set_title(t); ax.axis('off')
ax = fig.add_subplot(2, 1, 2)
ax.imshow(cv2.cvtColor(pano, cv2.COLOR_BGR2RGB)); ax.set_title('Stitched panorama'); ax.axis('off')
plt.tight_layout()
plt.savefig('L03-T09_result.png', dpi=110, bbox_inches='tight')
plt.show()
