"""Lab 07 Q3: Undistort a Live Camera Feed (calibrate once, save, undistort in real time)

Run: python L07_Q3.py <folder of checkerboard photos, or one of them (left01.jpg -> all left*.jpg)> [video source, default 0 = webcam]
     (calibration is skipped when camera_calib.npz already exists; delete it to recalibrate)

Approach:
1. Calibrate once (Lab 07 procedure): for every checkerboard photo (*.jpg / *.png in the folder),
   cv2.findChessboardCorners with CHECKERBOARD inner corners, cv2.cornerSubPix refinement, 3D object
   points (Z = 0) scaled by SQUARE_SIZE; cv2.calibrateCamera gives the camera matrix K and the
   distortion coefficients (k1, k2, p1, p2, k3). The mean reprojection error is printed.
2. Save K and dist with np.savez('camera_calib.npz', ...) and load them on later runs.
3. cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha=1) keeps all pixels; the undistortion maps are
   computed once with cv2.initUndistortRectifyMap and applied to every frame with cv2.remap
   (the same result as cv2.undistort, but much faster per frame).
4. cv2.VideoCapture(source): each frame is shown side by side, original | undistorted, with the FPS.
   q quits. Headless (CVASSIST_HEADLESS=1 or no camera): the calibration photos themselves are undistorted
   and saved, so the result can still be checked.

Observations:
- Lines of the checkerboard near the image border are bent in the original (barrel distortion, k1 < 0)
  and straight after undistortion.
"""
import glob
import os
import re
import sys
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt

CHECKERBOARD = (9, 6)          # inner corners per row, per column (OpenCV sample photos); change for your board
SQUARE_SIZE = 25.0             # mm; only scales the translation vectors
CALIB_FILE = 'camera_calib.npz'
MAX_FRAMES = 150
HEADLESS = os.environ.get('CVASSIST_HEADLESS') == '1'
CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


def calibrate(files):
    objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2) * SQUARE_SIZE
    objpoints, imgpoints, size, used = [], [], None, []
    for f in files:
        gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        ok, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, cv2.CALIB_CB_ADAPTIVE_THRESH +
                                                cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE)
        print(f'  {os.path.basename(f)}: corners {"found" if ok else "NOT found"}')
        if ok:
            objpoints.append(objp)
            imgpoints.append(cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), CRITERIA))
            size = gray.shape[::-1]
            used.append(f)
    if len(objpoints) < 3:
        print(f'Error: corners found in only {len(objpoints)} images (need >= 3; check CHECKERBOARD = {CHECKERBOARD})')
        sys.exit(1)
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, size, None, None)
    errs = [cv2.norm(ip, cv2.projectPoints(op, r, t, K, dist)[0], cv2.NORM_L2) / len(ip)
            for op, ip, r, t in zip(objpoints, imgpoints, rvecs, tvecs)]
    print(f'Calibrated from {len(used)} images, RMS {rms:.3f}px, mean reprojection error {np.mean(errs):.4f}px')
    return K, dist, used


arg = sys.argv[1] if len(sys.argv) > 1 else 'calib_images'
if os.path.isdir(arg):
    folder, pattern = arg, '*'
else:   # one photo given: use every photo with the same name prefix (left01.jpg -> left*.jpg)
    folder = os.path.dirname(os.path.abspath(arg))
    pattern = re.match(r'[^0-9]*', os.path.splitext(os.path.basename(arg))[0]).group(0) + '*'
files = sorted(glob.glob(os.path.join(folder, pattern + '.jpg')) + glob.glob(os.path.join(folder, pattern + '.png')))
if os.path.exists(CALIB_FILE):
    data = np.load(CALIB_FILE)
    K, dist, used = data['mtx'], data['dist'], files
    print(f'Loaded {CALIB_FILE}')
else:
    if not files:
        print(f'Error: no calibration images in {folder}')
        sys.exit(1)
    print(f'Calibrating with {len(files)} images in {folder}')
    K, dist, used = calibrate(files)
    np.savez(CALIB_FILE, mtx=K, dist=dist)
    print(f'Saved camera matrix and distortion coefficients to {CALIB_FILE}')
np.set_printoptions(precision=4, suppress=True)
print('Camera matrix K:\n', K, '\nDistortion (k1 k2 p1 p2 k3):', dist.ravel())

source = sys.argv[2] if len(sys.argv) > 2 else 0
cap = None if HEADLESS else cv2.VideoCapture(int(source) if str(source).isdigit() else source)
snap = None
if cap is not None and cap.isOpened():
    maps, n, t0 = None, 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if maps is None:
            h, w = frame.shape[:2]
            newK, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 1, (w, h))
            maps = cv2.initUndistortRectifyMap(K, dist, None, newK, (w, h), cv2.CV_16SC2)
        und = cv2.remap(frame, *maps, cv2.INTER_LINEAR)
        n += 1
        fps = n / (time.time() - t0)
        view = np.hstack([frame, und])
        cv2.putText(view, f'original | undistorted   {fps:.1f} FPS', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow('Live undistortion (q = quit)', view)
        snap = (frame, und)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
    print(f'Frames: {n}, average {n / max(time.time() - t0, 1e-6):.1f} FPS')
else:
    if not HEADLESS:
        print(f'Camera {source} not available: undistorting the calibration photos instead')
    frame = cv2.imread(used[0] if used else files[0])
    h, w = frame.shape[:2]
    newK, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 1, (w, h))
    t0 = time.time()
    und = cv2.undistort(frame, K, dist, None, newK)
    print(f'cv2.undistort on a {w}x{h} frame: {1000 * (time.time() - t0):.1f} ms')
    cv2.imwrite('L07-Q3_undistorted.png', und)
    snap = (frame, und)

if snap is not None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    axes[0].imshow(cv2.cvtColor(snap[0], cv2.COLOR_BGR2RGB)); axes[0].set_title('Original (distorted)')
    axes[1].imshow(cv2.cvtColor(snap[1], cv2.COLOR_BGR2RGB)); axes[1].set_title('Undistorted (cv2.undistort / remap)')
    for ax in axes:
        ax.axis('off')
    plt.tight_layout()
    plt.savefig('L07-Q3_result.png', dpi=110, bbox_inches='tight')
    plt.show()
