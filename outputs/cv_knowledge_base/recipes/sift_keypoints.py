"""SIFT keypoints on one image: detect, describe, draw with size and orientation

Asks: detect sift keypoints and draw them with orientation; sift keypoints and descriptors of one image; draw rich keypoints; cv2.SIFT_create detectAndCompute
Run: python sift_keypoints.py <image>

How it works: cv2.SIFT_create() finds scale-space extrema of the Difference of Gaussians, keeps stable ones
(keypoint localisation), assigns each a dominant orientation and builds a 128-value descriptor from 4x4
cells x 8 orientation bins. cv2.drawKeypoints with DRAW_RICH_KEYPOINTS draws a circle of the keypoint's
scale with a line for its orientation. Each keypoint has pt, size, angle, response, octave.
"""
import sys
import cv2

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
sift = cv2.SIFT_create()
kps, desc = sift.detectAndCompute(gray, None)
print(f'{len(kps)} keypoints, descriptors {None if desc is None else desc.shape}')
for k in sorted(kps, key=lambda k: -k.response)[:5]:
    print(f'  at ({k.pt[0]:.0f}, {k.pt[1]:.0f}) size {k.size:.1f} angle {k.angle:.0f} deg response {k.response:.3f}')
out = cv2.drawKeypoints(img, kps, None, color=(0, 255, 0), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
cv2.imwrite('sift_keypoints.jpg', out)
print('saved sift_keypoints.jpg')
