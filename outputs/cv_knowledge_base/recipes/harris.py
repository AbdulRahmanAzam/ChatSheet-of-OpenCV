"""Harris and Shi-Tomasi corner detection

Asks: harris corner detection; detect corners cornerharris; good features to track shi tomasi corners
Run: python harris.py <image>

How it works: for each pixel the structure matrix M (sums of Ix^2, IxIy, Iy^2 over blockSize) says how the
window changes when shifted; Harris response R = det(M) - k trace(M)^2 (k = 0.04-0.06): large R = corner,
negative = edge, small = flat. Keep R > 1% of max. cv2.goodFeaturesToTrack (Shi-Tomasi, min eigenvalue)
returns the N strongest corners at least minDistance apart - usually what you want for tracking.
"""
import sys
import cv2
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
gray = np.float32(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
R = cv2.cornerHarris(gray, blockSize=2, ksize=3, k=0.04)
R = cv2.dilate(R, None)
harris = img.copy()
harris[R > 0.01 * R.max()] = (0, 0, 255)
print(f'Harris: {int((R > 0.01 * R.max()).sum())} corner pixels (R > 1% of max)')
pts = cv2.goodFeaturesToTrack(gray, maxCorners=100, qualityLevel=0.01, minDistance=10)
shi = img.copy()
for x, y in (pts.reshape(-1, 2) if pts is not None else []):
    cv2.circle(shi, (int(x), int(y)), 4, (0, 255, 0), -1)
print(f'Shi-Tomasi: {0 if pts is None else len(pts)} corners')
cv2.imwrite('harris.png', harris)
cv2.imwrite('shi_tomasi.png', shi)
