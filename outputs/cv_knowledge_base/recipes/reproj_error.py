"""Mean reprojection error of a camera calibration (cv2.projectPoints)

Asks: compute reprojection error after calibration; mean reprojection error projectPoints; check calibration accuracy
Run: python reproj_error.py <folder with checkerboard photos>

How it works: project the board's 3D points back into each image with the estimated pose (rvec, tvec),
K and dist (cv2.projectPoints) and measure the distance to the detected corners:
error_i = ||detected - projected||_2 / N, mean over images. Below about 0.5 px is a good calibration;
a single image with a much larger error is usually a bad detection: remove it and calibrate again.
"""
import glob
import os
import sys
import cv2
import numpy as np

CHECKERBOARD = (9, 6)
folder = sys.argv[1] if len(sys.argv) > 1 else 'images'
files = sorted(glob.glob(os.path.join(folder, '*.jpg')) + glob.glob(os.path.join(folder, '*.png')))
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
obj, img_pts, names, size = [], [], [], None
for f in files:
    g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    if g is None:
        continue
    ok, c = cv2.findChessboardCorners(g, CHECKERBOARD, None)
    if ok:
        obj.append(objp)
        img_pts.append(cv2.cornerSubPix(g, c, (11, 11), (-1, -1), crit))
        names.append(os.path.basename(f))
        size = g.shape[::-1]
if len(obj) < 3:
    print('Need at least 3 checkerboard views')
    sys.exit(1)
rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj, img_pts, size, None, None)
errors = []
for name, op, ip, r, t in zip(names, obj, img_pts, rvecs, tvecs):
    projected, _ = cv2.projectPoints(op, r, t, K, dist)
    e = cv2.norm(ip, projected, cv2.NORM_L2) / len(projected)
    errors.append(e)
    print(f'{name:16s} error {e:.4f}')
print(f'mean reprojection error: {np.mean(errors):.4f}   (calibrateCamera RMS: {rms:.3f} px)')
