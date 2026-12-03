"""Sharpening: a sharpen kernel with filter2D, and unsharp masking

Asks: sharpen an image with a kernel using filter2D; image sharpening; unsharp mask; custom kernel with cv2.filter2D
Run: python sharpen.py <image>

How it works: the kernel [[0,-1,0],[-1,5,-1],[0,-1,0]] is the identity plus a negative Laplacian: it adds the
edge detail back on top of the image. Its weights sum to 1, so overall brightness stays the same.
cv2.filter2D(img, -1, kernel) applies any kernel (-1 = same depth as input). Unsharp masking:
sharp = img + amount * (img - GaussianBlur(img)) = cv2.addWeighted(img, 1 + amount, blur, -amount, 0).
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32)
sharp = cv2.filter2D(img, -1, kernel)
blur = cv2.GaussianBlur(img, (0, 0), 3)
unsharp = cv2.addWeighted(img, 1.5, blur, -0.5, 0)


def sharpness(im):
    return cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


print(f'sharpness (variance of Laplacian): original {sharpness(img):.0f}, kernel {sharpness(sharp):.0f}, '
      f'unsharp mask {sharpness(unsharp):.0f}')
cv2.imwrite('sharpened.jpg', sharp)
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, im, t in zip(axes, (img, sharp, unsharp), ('Original', 'Sharpen kernel (filter2D)', 'Unsharp mask')):
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_title(t); ax.axis('off')
plt.tight_layout(); plt.savefig('sharpen.png', dpi=100, bbox_inches='tight'); plt.show()
