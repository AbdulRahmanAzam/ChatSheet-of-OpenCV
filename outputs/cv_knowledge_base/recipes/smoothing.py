"""Smoothing filters compared: average, Gaussian, median and bilateral blur

Asks: apply gaussian blur and median blur to an image; compare smoothing filters; bilateral filter blur noise removal
Run: python smoothing.py <image> [kernel size]

How it works: cv2.blur = mean of the k x k window; cv2.GaussianBlur weights the centre more (less blocky);
cv2.medianBlur takes the median (best for salt-and-pepper noise, keeps edges); cv2.bilateralFilter averages
only pixels that are near in space AND similar in colour (smooths while keeping edges, slower). Kernel
sizes must be odd. The script adds salt-and-pepper noise to show the difference.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
k = int(sys.argv[2]) if len(sys.argv) > 2 else 5
k += k % 2 == 0                                   # odd kernel
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
rng = np.random.default_rng(0)
noisy = img.copy()
m = rng.random(img.shape[:2])
noisy[m < 0.02] = 0
noisy[m > 0.98] = 255
results = {'Noisy (2% salt & pepper)': noisy,
           f'Average {k}x{k}': cv2.blur(noisy, (k, k)),
           f'Gaussian {k}x{k}': cv2.GaussianBlur(noisy, (k, k), 0),
           f'Median {k}': cv2.medianBlur(noisy, k),
           'Bilateral (9, 75, 75)': cv2.bilateralFilter(noisy, 9, 75, 75)}
fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 4))
for ax, (t, im) in zip(axes, results.items()):
    err = np.abs(im.astype(float) - img).mean()
    print(f'{t:26s} mean error vs original {err:5.1f}')
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_title(t); ax.axis('off')
plt.tight_layout(); plt.savefig('smoothing.png', dpi=100, bbox_inches='tight'); plt.show()
