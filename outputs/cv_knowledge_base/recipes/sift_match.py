"""SIFT feature matching with the ratio test, and finding the object in a scene with a homography

Asks: match sift features between two images ratio test; find an object in a scene with sift and homography; locate a known object in another image; sift keypoint matching bfmatcher knnmatch lowe ratio; sift descriptors match
Run: python sift_match.py <object image> <scene image>

How it works: SIFT finds scale- and rotation-invariant keypoints (DoG extrema) with 128-D descriptors;
BFMatcher (L2 norm) knnMatch k=2 gives the two nearest descriptors; Lowe's ratio test keeps a match only if
the best is clearly better than the second (d1 < 0.75 d2) - this removes ambiguous matches on repeated
texture. cv2.findHomography(..., cv2.RANSAC) on the kept matches removes the remaining outliers; mapping the
object's 4 corners with cv2.perspectiveTransform outlines it in the scene (needs >= MIN_MATCHES good matches).
"""
import sys
import cv2
import numpy as np

p1 = sys.argv[1] if len(sys.argv) > 1 else 'a.jpg'
p2 = sys.argv[2] if len(sys.argv) > 2 else 'b.jpg'
a, b = cv2.imread(p1), cv2.imread(p2)
if a is None or b is None:
    print('Error: could not load both images')
    sys.exit(1)
sift = cv2.SIFT_create()
ka, da = sift.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None)
kb, db = sift.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None)
pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
print(f'keypoints {len(ka)} / {len(kb)}, matches after ratio test: {len(good)}')
MIN_MATCHES = 10
if len(good) >= MIN_MATCHES:
    H, mask = cv2.findHomography(np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2),
                                 np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2), cv2.RANSAC, 5.0)
    h, w = a.shape[:2]
    corners = cv2.perspectiveTransform(np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]).reshape(-1, 1, 2), H)
    b = cv2.polylines(b.copy(), [np.int32(corners)], True, (0, 255, 0), 3)
    print(f'RANSAC inliers: {int(mask.sum())}; object found at {np.int32(corners).reshape(-1, 2).tolist()}')
else:
    print(f'object not found (need {MIN_MATCHES} good matches)')
vis = cv2.drawMatches(a, ka, b, kb, good[:60], None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
cv2.imwrite('sift_matches.jpg', vis)
