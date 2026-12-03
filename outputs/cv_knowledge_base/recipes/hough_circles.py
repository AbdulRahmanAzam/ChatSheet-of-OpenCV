"""Detect circles with cv2.HoughCircles

Asks: detect circles with houghcircles; find round objects hough circle transform; circle detection code
Run: python hough_circles.py <image> [min_radius max_radius]

How it works: HOUGH_GRADIENT runs Canny (param1 = high threshold), lets every edge pixel vote along its
gradient direction for possible centres, keeps centres with >= param2 votes that are minDist apart, then
finds the best radius in [minRadius, maxRadius]. Median blur first (texture makes false circles).
Lower param2 = more circles (and more false ones). Output rows: (x, y, r).
"""
import sys
import cv2
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else 'coins.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
gray = cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 5)
side = min(gray.shape)
rmin = int(sys.argv[2]) if len(sys.argv) > 3 else int(0.03 * side)
rmax = int(sys.argv[3]) if len(sys.argv) > 3 else int(0.15 * side)
circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=int(1.5 * rmin), param1=100, param2=30,
                           minRadius=rmin, maxRadius=rmax)
circles = np.empty((0, 3), int) if circles is None else np.round(circles[0]).astype(int)
for x, y, r in circles:
    cv2.circle(img, (x, y), r, (0, 255, 0), 2)
    cv2.circle(img, (x, y), 2, (0, 0, 255), 3)
print(f'{len(circles)} circles (radius {rmin}-{rmax}px):', circles.tolist()[:10])
cv2.imwrite('circles.jpg', img)
