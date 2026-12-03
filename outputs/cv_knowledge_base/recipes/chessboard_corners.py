"""Detect, refine and draw checkerboard (chessboard) corners

Asks: detect and draw chessboard corners; find inner corners of a checkerboard; cornerSubPix refine corners
Run: python chessboard_corners.py <checkerboard photo>

How it works: cv2.findChessboardCorners(gray, (cols, rows)) looks for the given number of INNER corners
and returns them row by row; cv2.cornerSubPix moves each to sub-pixel accuracy inside an 11x11 window;
cv2.drawChessboardCorners draws them in colour, connected in detection order. If nothing is found, check
the pattern size (a 10x7-square board has 9x6 inner corners) - the script also tries common sizes.
"""
import sys
import cv2

PATTERNS = [(9, 6), (7, 6), (6, 9), (8, 6), (7, 7), (9, 7)]
path = sys.argv[1] if len(sys.argv) > 1 else 'chessboard.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
for pattern in PATTERNS:
    ok, corners = cv2.findChessboardCorners(gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
    if ok:
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                   (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
        cv2.drawChessboardCorners(img, pattern, corners, ok)
        print(f'pattern {pattern}: {len(corners)} corners; first {corners[0].ravel().round(2)}, last {corners[-1].ravel().round(2)}')
        break
else:
    print('No checkerboard found with the tried pattern sizes')
cv2.imwrite('corners.jpg', img)
