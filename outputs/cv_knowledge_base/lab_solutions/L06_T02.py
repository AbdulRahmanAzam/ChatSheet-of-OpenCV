"""Lab 06 Task 2: Asset Tracking in a Computer Lab Using SIFT

Run: python L06_T02.py <asset reference 1> [<asset reference 2> ...] <lab scene image>
     (each reference is a photo of one asset - monitor, keyboard, CPU box - named after the asset)

Approach:
1. SIFT keypoints + descriptors for every reference asset and for the scene (grayscale).
2. Brute-force matching (L2) with k=2 nearest neighbours and Lowe's ratio test (0.75) keeps distinctive
   matches only.
3. With >= MIN_MATCHES good matches, cv2.findHomography(RANSAC, 5 px) maps the reference into the scene;
   the reference corners projected with H give the asset's outline (cv2.perspectiveTransform).
4. Inventory table: asset name, good matches, RANSAC inliers, found yes/no, position. Each found asset
   is outlined and labelled in the scene; the match lines of the first asset are drawn too.

Observations:
- SIFT is invariant to scale and rotation, so an asset photographed closer, farther or tilted is still
  recognised; the inlier count shows how sure the detection is.
- Identical models (ten identical monitors) cannot be told apart by appearance; give each unit a
  distinctive label/sticker as reference, or track position.
"""
import sys
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

RATIO = 0.75
MIN_MATCHES = 10
COLOURS = [(0, 255, 0), (255, 0, 255), (0, 200, 255), (255, 128, 0)]

if len(sys.argv) < 3:
    refs_p, scene_p = ['monitor.jpg'], 'lab_scene.jpg'
else:
    refs_p, scene_p = sys.argv[1:-1], sys.argv[-1]
scene = cv2.imread(scene_p)
if scene is None:
    print(f'Error: could not load {scene_p}')
    sys.exit(1)

sift = cv2.SIFT_create()
matcher = cv2.BFMatcher(cv2.NORM_L2)
ks, ds = sift.detectAndCompute(cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY), None)
out = scene.copy()
first_vis = None
print(f'Scene: {len(ks)} SIFT keypoints')
print(f'{"asset":<20}{"keypoints":>10}{"good":>7}{"inliers":>9}  found  centre')
for i, rp in enumerate(refs_p):
    ref = cv2.imread(rp)
    if ref is None:
        print(f'Error: could not load {rp}')
        sys.exit(1)
    name = Path(rp).stem
    kr, dr = sift.detectAndCompute(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), None)
    good = [m for m, n in (p for p in matcher.knnMatch(dr, ds, k=2) if len(p) == 2) if m.distance < RATIO * n.distance] \
        if dr is not None and ds is not None else []
    found, inl, centre, mask = False, 0, '-', None
    if len(good) >= MIN_MATCHES:
        src = np.float32([kr[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([ks[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H is not None:
            inl = int(mask.sum())
            h, w = ref.shape[:2]
            quad = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), H)
            found = inl >= MIN_MATCHES and cv2.isContourConvex(np.int32(quad))
            if found:
                col = COLOURS[i % len(COLOURS)]
                cv2.polylines(out, [np.int32(quad)], True, col, 4)
                c = quad.reshape(4, 2).mean(0)
                centre = f'({c[0]:.0f}, {c[1]:.0f})'
                cv2.putText(out, name, (int(quad[0, 0, 0]), int(quad[0, 0, 1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
    print(f'{name:<20}{len(kr):>10}{len(good):>7}{inl:>9}  {"yes" if found else "no ":<5}  {centre}')
    if first_vis is None:
        first_vis = cv2.drawMatches(ref, kr, out, ks, good, None, matchColor=(0, 255, 0),
                                    matchesMask=None if mask is None else mask.ravel().tolist(),
                                    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

fig, axes = plt.subplots(1, 2, figsize=(20, 7), gridspec_kw={'width_ratios': [first_vis.shape[1], out.shape[1]]})
axes[0].imshow(cv2.cvtColor(first_vis, cv2.COLOR_BGR2RGB)); axes[0].set_title('SIFT inlier matches (first asset)')
axes[1].imshow(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)); axes[1].set_title('Recognised assets in the lab scene')
for ax in axes:
    ax.axis('off')
plt.tight_layout()
plt.savefig('L06-T02_result.png', dpi=110, bbox_inches='tight')
plt.show()
