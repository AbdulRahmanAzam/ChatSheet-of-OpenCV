"""Lab 06 Task 5: Your Panoramic Image (SIFT stitching)

Run: python L06_T05.py <img1> <img2> [<img3> ...]    (left-to-right order, overlapping)

Approach:
1. SIFT keypoints and descriptors for every image.
2. Adjacent pairs (i, i+1): BFMatcher k-NN + Lowe ratio test 0.75; cv2.findHomography with RANSAC
   gives H(i+1 -> i). Matches/inliers per pair are printed.
3. The middle image is the reference (least distortion). Homographies are chained to it:
   H(k -> mid) = H(k-1 -> k-2 ...) products for images on the right, inverses for images on the left.
4. All warped image corners give the panorama canvas; a translation moves everything to positive
   coordinates. Each image is warped with cv2.warpPerspective(T @ H(k -> mid)).
5. Blending: each pixel is a weighted average, weight = distance to the image border (distanceTransform),
   so seams fade instead of showing a hard edge. Black borders are cropped at the end.

Observations:
- Straight lines stay straight across the seams when the homographies are correct.
- The outer images are stretched (projective warp to a flat plane); with a very wide view, a cylindrical
  projection would be needed.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

RATIO = 0.75
MAX_SIDE = 1000       # images are downscaled to this size for speed


def load(p):
    im = cv2.imread(p)
    if im is None:
        print(f'Error: could not load {p}')
        sys.exit(1)
    s = min(1.0, MAX_SIDE / max(im.shape[:2]))
    return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


paths = sys.argv[1:] if len(sys.argv) > 2 else ['pano1.jpg', 'pano2.jpg', 'pano3.jpg']
imgs = [load(p) for p in paths]
sift = cv2.SIFT_create()
feats = [sift.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None) for im in imgs]
bf = cv2.BFMatcher(cv2.NORM_L2)

pair_H = []          # pair_H[i] maps image i+1 into image i
print(f'{"pair":<8}{"good matches":>14}{"inliers":>9}')
for i in range(len(imgs) - 1):
    (ka, da), (kb, db) = feats[i], feats[i + 1]
    good = [m for m, n in (p for p in bf.knnMatch(db, da, k=2) if len(p) == 2) if m.distance < RATIO * n.distance]
    if len(good) < 10:
        print(f'Error: images {i + 1} and {i + 2} do not overlap enough ({len(good)} matches)')
        sys.exit(1)
    src = np.float32([kb[m.queryIdx].pt for m in good])
    dst = np.float32([ka[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    pair_H.append(H)
    print(f'{f"{i + 1}-{i + 2}":<8}{len(good):>14}{int(mask.sum()):>9}')

mid = len(imgs) // 2
to_mid = []
for k in range(len(imgs)):
    H = np.eye(3)
    if k > mid:
        for j in range(mid, k):
            H = H @ pair_H[j]
    elif k < mid:
        for j in range(k, mid):
            H = H @ np.linalg.inv(pair_H[j])
        # the product above maps mid -> k; we need k -> mid
        H = np.linalg.inv(np.linalg.multi_dot([pair_H[j] for j in range(k, mid)]) if mid - k > 1 else pair_H[k])
    to_mid.append(H)

corners = []
for im, H in zip(imgs, to_mid):
    h, w = im.shape[:2]
    corners.append(cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), H))
allc = np.vstack(corners).reshape(-1, 2)
x0, y0 = np.floor(allc.min(0)).astype(int)
x1, y1 = np.ceil(allc.max(0)).astype(int)
T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
size = (int(x1 - x0), int(y1 - y0))
acc = np.zeros((size[1], size[0], 3), np.float32)
wsum = np.zeros((size[1], size[0]), np.float32)
for im, H in zip(imgs, to_mid):
    warped = cv2.warpPerspective(im, T @ H, size).astype(np.float32)
    m = cv2.warpPerspective(np.full(im.shape[:2], 255, np.uint8), T @ H, size)
    wgt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    acc += warped * wgt[..., None]
    wsum += wgt
pano = np.uint8(np.clip(acc / np.maximum(wsum, 1e-6)[..., None], 0, 255))
ys, xs = np.nonzero(wsum > 0)
pano = pano[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
print(f'Reference image: {mid + 1}; panorama {pano.shape[1]}x{pano.shape[0]}')
cv2.imwrite('L06-T05_panorama.jpg', pano)

fig = plt.figure(figsize=(18, 9))
for i, im in enumerate(imgs):
    ax = fig.add_subplot(2, len(imgs), i + 1)
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_title(f'Input {i + 1}'); ax.axis('off')
ax = fig.add_subplot(2, 1, 2)
ax.imshow(cv2.cvtColor(pano, cv2.COLOR_BGR2RGB)); ax.set_title('Stitched panorama (SIFT + RANSAC homography)'); ax.axis('off')
plt.tight_layout()
plt.savefig('L06-T05_result.png', dpi=110, bbox_inches='tight')
plt.show()
