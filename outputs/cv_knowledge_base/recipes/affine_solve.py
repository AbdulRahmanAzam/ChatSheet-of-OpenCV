"""Solve the 6 affine parameters from 3 point correspondences with linear equations (NumPy), then undo the warp

Asks: find the 6 affine parameters from 3 point correspondences by solving linear equations; solve affine matrix manually numpy linalg solve; estimate affine transform from point pairs without getAffineTransform
Run: python affine_solve.py [image]      (without an image a test pattern is used)

How it works: an affine map x' = a x + b y + c, y' = d x + e y + f has 6 unknowns; each point pair gives 2
equations, so 3 non-collinear pairs give a 6x6 linear system A p = b, solved with np.linalg.solve (with more
pairs use np.linalg.lstsq). The result equals cv2.getAffineTransform. To undo a distortion, solve the map from
the distorted points back to the original points (or invert the 3x3 form [[a,b,c],[d,e,f],[0,0,1]]) and
apply it with cv2.warpAffine.
"""
import sys
import cv2
import numpy as np


def solve_affine(src, dst):
    """2x3 affine matrix M with dst = M @ [x, y, 1] for 3 (or more) point pairs."""
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0]); b.append(u)
        A.append([0, 0, 0, x, y, 1]); b.append(v)
    A, b = np.array(A, float), np.array(b, float)
    p = np.linalg.solve(A, b) if len(A) == 6 else np.linalg.lstsq(A, b, rcond=None)[0]
    return p.reshape(2, 3)


path = sys.argv[1] if len(sys.argv) > 1 else None
img = cv2.imread(path) if path else None
if img is None:
    img = np.full((300, 400, 3), 255, np.uint8)
    for x in range(0, 400, 40):
        cv2.line(img, (x, 0), (x, 299), (0, 0, 0), 1)
    for y in range(0, 300, 40):
        cv2.line(img, (0, y), (399, y), (0, 0, 0), 1)
    cv2.putText(img, 'AFFINE', (90, 170), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
h, w = img.shape[:2]
src = np.float32([[0, 0], [w - 1, 0], [0, h - 1]])
dst = np.float32([[0.1 * w, 0.2 * h], [0.9 * w, 0.05 * h], [0.2 * w, 0.9 * h]])   # the "glitch"
M = solve_affine(src, dst)
distorted = cv2.warpAffine(img, M, (w, h))
M_back = solve_affine(dst, src)                                                   # undo: map back
restored = cv2.warpAffine(distorted, M_back, (w, h))
np.set_printoptions(precision=4, suppress=True)
print('affine parameters [a b c; d e f]:\n', M)
print('same as cv2.getAffineTransform:', np.allclose(M, cv2.getAffineTransform(src, dst)))
print('inverse (undo) matrix:\n', M_back)
inner = (slice(h // 4, 3 * h // 4), slice(w // 4, 3 * w // 4))
print(f'mean abs difference restored vs original (centre): {np.abs(restored[inner].astype(int) - img[inner]).mean():.2f}')
cv2.imwrite('affine_distorted.png', distorted)
cv2.imwrite('affine_restored.png', restored)
