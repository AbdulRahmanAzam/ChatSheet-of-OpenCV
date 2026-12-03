"""Detect straight line segments with the probabilistic Hough transform (cv2.HoughLinesP)

Asks: detect straight lines with probabilistic hough transform; houghlinesp example; draw line segments hough
Run: python hough_lines.py <image>

How it works: Canny edges -> every edge pixel votes for all lines (rho, theta) through it -> accumulator
peaks with >= threshold votes are lines. HoughLinesP returns segments (x1, y1, x2, y2) directly:
minLineLength drops short pieces, maxLineGap joins broken ones. cv2.HoughLines (standard) returns infinite
lines as (rho, theta) instead.
"""
import sys
import cv2
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0), 50, 150)
lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=50, minLineLength=40, maxLineGap=10)
lines = np.empty((0, 4), int) if lines is None else lines.reshape(-1, 4)
for x1, y1, x2, y2 in lines:
    cv2.line(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
print(f'{len(lines)} line segments; first: {lines[:3].tolist()}')
cv2.imwrite('lines.jpg', img)
