"""Undistort an image with the camera matrix and distortion coefficients

Asks: undistort an image; remove lens distortion with cv2.undistort; getOptimalNewCameraMatrix
Run: python undistort.py <image> [camera_calib.npz]     (the .npz comes from the calibration recipe)

How it works: cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha) chooses the output camera
(alpha = 1 keeps every pixel with black borders, alpha = 0 crops to valid pixels only; roi gives that crop);
cv2.undistort maps every pixel through the inverse distortion model. For video, compute the maps once with
cv2.initUndistortRectifyMap and call cv2.remap per frame (much faster).
Without a calibration file, example values for the OpenCV left*.jpg sample camera are used.
"""
import os
import sys
import cv2
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
calib = sys.argv[2] if len(sys.argv) > 2 else 'camera_calib.npz'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
if os.path.exists(calib):
    data = np.load(calib)
    K, dist = data['mtx'], data['dist']
else:
    print(f'{calib} not found: using example values (calibrate your own camera first)')
    K = np.array([[536.1, 0, 342.4], [0, 536.0, 235.5], [0, 0, 1]])
    dist = np.array([[-0.265, -0.047, 0.0018, -0.0003, 0.252]])
h, w = img.shape[:2]
newK, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 1, (w, h))
und = cv2.undistort(img, K, dist, None, newK)
x, y, rw, rh = roi
cropped = und[y:y + rh, x:x + rw]
cv2.imwrite('undistorted.jpg', und)
cv2.imwrite('undistorted_cropped.jpg', cropped)
print(f'saved undistorted.jpg ({w}x{h}) and undistorted_cropped.jpg ({rw}x{rh}, valid pixels only)')
