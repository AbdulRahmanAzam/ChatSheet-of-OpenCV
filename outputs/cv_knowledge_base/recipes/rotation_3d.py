"""3D rotation matrices about the x, y and z axes applied to points (NumPy)

Asks: rotate 3D points around x y z axes; 3d rotation matrix numpy; rotate a point cloud
Run: python rotation_3d.py

How it works: Rx(a) = [[1,0,0],[0,c,-s],[0,s,c]], Ry(a) = [[c,0,s],[0,1,0],[-s,0,c]],
Rz(a) = [[c,-s,0],[s,c,0],[0,0,1]] (c = cos a, s = sin a). Points are rows, so rotated = P @ R.T.
Combined rotation R = Rz @ Ry @ Rx applies Rx first. R is orthonormal: R^T R = I, det R = 1, lengths kept.
cv2.Rodrigues converts between a rotation matrix and a rotation vector (axis * angle) as used by calibration.
"""
import cv2
import numpy as np


def Rx(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


np.set_printoptions(precision=3, suppress=True)
P = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], float)       # points as rows
for name, R in (('Rx(90)', Rx(90)), ('Ry(90)', Ry(90)), ('Rz(90)', Rz(90))):
    print(f'{name}: {P @ R.T}'.replace('\n', ' '))
R = Rz(30) @ Ry(20) @ Rx(10)
moved = P @ R.T + np.array([0.5, 0, 2.0])                                 # rotate, then translate
print('combined R:\n', R, '\northonormal:', np.allclose(R.T @ R, np.eye(3)), ' det:', round(np.linalg.det(R), 6))
print('rotated + translated points:\n', moved)
rvec, _ = cv2.Rodrigues(R)
print('rotation vector (axis*angle):', rvec.ravel(), f'= {np.degrees(np.linalg.norm(rvec)):.2f} deg')
