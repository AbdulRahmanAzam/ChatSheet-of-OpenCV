"""Camera calibration with checkerboard photos: camera matrix and distortion coefficients

Asks: calibrate a camera with chessboard images; find camera matrix and distortion coefficients; cv2.calibrateCamera checkerboard
Run: python calibrate.py <folder with checkerboard photos>   (or a glob such as "calib/*.jpg")

How it works (Lab 07): for each photo find the inner corners (cv2.findChessboardCorners), refine them to
sub-pixel accuracy (cv2.cornerSubPix), pair them with the board's 3D points (Z = 0, spaced by the square
size); cv2.calibrateCamera solves for K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], the distortion
(k1, k2, p1, p2, k3) and one rotation + translation per photo. Use 10-20 photos with the board at
different angles and positions. CHECKERBOARD counts INNER corners (a 10x7-square board has 9x6).
"""
import glob
import os
import sys
import cv2
import numpy as np

CHECKERBOARD = (9, 6)     # inner corners per row, per column
SQUARE = 25.0             # square size in mm (scales tvecs only)
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

arg = sys.argv[1] if len(sys.argv) > 1 else 'images'
files = sorted(glob.glob(os.path.join(arg, '*.jpg')) + glob.glob(os.path.join(arg, '*.png'))) if os.path.isdir(arg) else sorted(glob.glob(arg))
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2) * SQUARE
objpoints, imgpoints, size = [], [], None
for f in files:
    gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        continue
    ok, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE)
    if ok:
        objpoints.append(objp)
        imgpoints.append(cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria))
        size = gray.shape[::-1]
print(f'corners found in {len(objpoints)} of {len(files)} images')
if len(objpoints) < 3:
    print('Need at least 3 good views (check CHECKERBOARD)')
    sys.exit(1)
rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, size, None, None)
np.set_printoptions(precision=4, suppress=True)
print(f'RMS reprojection error: {rms:.3f} px')
print('Camera matrix K:\n', K)
print('Distortion (k1 k2 p1 p2 k3):', dist.ravel())
np.savez('camera_calib.npz', mtx=K, dist=dist)
print('saved camera_calib.npz')
