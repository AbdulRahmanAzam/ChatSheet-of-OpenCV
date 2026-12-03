"""Sobel gradients: x, y derivatives, gradient magnitude and direction

Asks: sobel gradient magnitude of an image; sobel x and y edges; image gradients cv2.Sobel; laplacian edges
Run: python sobel.py <image>

How it works: cv2.Sobel(gray, cv2.CV_64F, 1, 0) is the x derivative (responds to vertical edges), (0, 1) the y
derivative. Use a float depth (CV_64F) so negative slopes are kept; then magnitude = sqrt(gx^2 + gy^2),
direction = atan2(gy, gx). cv2.convertScaleAbs scales back to 0-255 for display. The Laplacian (second
derivative, cv2.Laplacian) responds to edges in every direction at once but is more sensitive to noise.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
if gray is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
blur = cv2.GaussianBlur(gray, (3, 3), 0)
gx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
gy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
mag = np.sqrt(gx ** 2 + gy ** 2)
angle = np.degrees(np.arctan2(gy, gx))
lap = cv2.Laplacian(blur, cv2.CV_64F)
print(f'max |gx| {np.abs(gx).max():.0f}, max |gy| {np.abs(gy).max():.0f}, max magnitude {mag.max():.0f}')
mag8 = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
cv2.imwrite('sobel_magnitude.png', mag8)
fig, axes = plt.subplots(1, 5, figsize=(20, 4))
for ax, im, t in zip(axes, (gray, cv2.convertScaleAbs(gx), cv2.convertScaleAbs(gy), mag8, cv2.convertScaleAbs(lap)),
                     ('Original', 'Sobel x', 'Sobel y', 'Magnitude', 'Laplacian')):
    ax.imshow(im, cmap='gray'); ax.set_title(t); ax.axis('off')
plt.tight_layout(); plt.savefig('sobel.png', dpi=100, bbox_inches='tight'); plt.show()
