"""Two-view structure from motion: essential matrix, camera pose and triangulated 3D points

Asks: estimate camera pose and triangulate 3D points from two images; essential matrix recoverPose triangulatePoints; two view reconstruction
Run: python sfm_two_view.py <image1> <image2> [focal_px]

How it works: SIFT matches (ratio test) -> cv2.findEssentialMat(pts1, pts2, K, RANSAC) rejects wrong
matches using the epipolar constraint x2^T E x1 = 0 -> cv2.recoverPose gives R and the translation
direction t (scale unknown) -> projection matrices P1 = K[I|0], P2 = K[R|t] -> cv2.triangulatePoints ->
divide by the 4th coordinate. K needs the focal length in pixels (calibration); default 1.2 x width.
"""
import sys
import cv2
import numpy as np

p1 = sys.argv[1] if len(sys.argv) > 1 else 'view1.jpg'
p2 = sys.argv[2] if len(sys.argv) > 2 else 'view2.jpg'
a, b = cv2.imread(p1, cv2.IMREAD_GRAYSCALE), cv2.imread(p2, cv2.IMREAD_GRAYSCALE)
if a is None or b is None:
    print('Error: could not load both images')
    sys.exit(1)
h, w = a.shape
f = float(sys.argv[3]) if len(sys.argv) > 3 else 1.2 * w
K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
sift = cv2.SIFT_create()
ka, da = sift.detectAndCompute(a, None)
kb, db = sift.detectAndCompute(b, None)
good = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < 0.75 * n.distance]
pa = np.float32([ka[m.queryIdx].pt for m in good])
pb = np.float32([kb[m.trainIdx].pt for m in good])
E, mask = cv2.findEssentialMat(pa, pb, K, cv2.RANSAC, 0.999, 1.0)
inl = mask.ravel() == 1
_, R, t, _ = cv2.recoverPose(E, pa[inl], pb[inl], K)
X = cv2.triangulatePoints(K @ np.hstack([np.eye(3), np.zeros((3, 1))]), K @ np.hstack([R, t]), pa[inl].T, pb[inl].T)
X = (X[:3] / X[3]).T
X = X[X[:, 2] > 0]
np.set_printoptions(precision=3, suppress=True)
print(f'{len(good)} matches, {inl.sum()} essential-matrix inliers, {len(X)} 3D points in front of the cameras')
print('R:\n', R, '\nt (direction):', t.ravel())
print('first 3D points:\n', X[:5])
np.savetxt('points3d.xyz', X, fmt='%.4f')
print('saved points3d.xyz (open in MeshLab / CloudCompare)')
