"""Perspective transform with four source and four destination points (getPerspectiveTransform + warpPerspective)

Asks: apply a perspective transform with four points; warpPerspective getPerspectiveTransform example; tilt an image in perspective
Run: python perspective_warp.py <image>

How it works: four point pairs fix the 3x3 homography M (8 unknowns, 2 equations per pair):
M = cv2.getPerspectiveTransform(src, dst); cv2.warpPerspective(img, M, (w, h)) moves every pixel.
Here (as in the Lab 07 manual) the image corners are mapped to a trapezoid whose top edge is pulled in:
the picture looks tilted away. Swapping src and dst undoes a tilt (unwarping, `cvassist lab L07-Q2`).
"""
import sys
import cv2
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
h, w = img.shape[:2]
src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])          # TL, TR, BR, BL
dx, dy = w // 5, h // 4
dst = np.float32([[dx, dy], [w - 1 - dx, dy], [w - 1, h - 1], [0, h - 1]])
M = cv2.getPerspectiveTransform(src, dst)
tilted = cv2.warpPerspective(img, M, (w, h))
back = cv2.warpPerspective(tilted, cv2.getPerspectiveTransform(dst, src), (w, h))
np.set_printoptions(precision=5, suppress=True)
print('Homography M:\n', M)
cv2.imwrite('tilted.jpg', tilted)
cv2.imwrite('unwarped.jpg', back)
print('saved tilted.jpg and unwarped.jpg')
