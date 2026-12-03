"""Convert points to homogeneous coordinates and back; apply a 3x3 transform

Asks: convert 2D points to homogeneous coordinates and back; cartesian to homogeneous numpy; apply homography to points
Run: python homogeneous.py

How it works: (x, y) -> (x, y, 1); any (wx, wy, w) with w != 0 is the same point; back: divide by the last
coordinate. A 3x3 matrix then does translation, rotation, scaling and projective maps with one product.
OpenCV helpers: cv2.convertPointsToHomogeneous / cv2.convertPointsFromHomogeneous and
cv2.perspectiveTransform(points[None], H) (does the division for you).
"""
import cv2
import numpy as np


def to_h(pts):
    pts = np.asarray(pts, float)
    return np.hstack([pts, np.ones((len(pts), 1))])


def from_h(ph):
    ph = np.asarray(ph, float)
    return ph[:, :-1] / ph[:, -1:]


pts = np.array([[10, 20], [30, 40], [0, 0]], float)
H = np.array([[1, 0.2, 5], [0, 1, -3], [0.001, 0.002, 1]])        # any 3x3 transform (here projective)
ph = to_h(pts)
print('homogeneous:\n', ph)
mapped = from_h(ph @ H.T)
print('mapped by H:\n', mapped.round(4))
print('same as cv2.perspectiveTransform:', np.allclose(mapped, cv2.perspectiveTransform(pts[None], H)[0]))
print('scaled copy (x3) is the same point:', from_h(3 * ph[:1]))
print('cv2 helper:', cv2.convertPointsToHomogeneous(pts.astype(np.float32)).reshape(-1, 3)[0])
