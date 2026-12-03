"""Colour quantisation / segmentation with cv2.kmeans (K colours)

Asks: k means color quantization; cv2.kmeans reduce image to k colors; kmeans clustering pixels
Run: python kmeans.py <image> [K]

How it works: reshape the image to N x 3 pixel vectors, convert to float32, cv2.kmeans groups them into K
clusters (criteria: stop after 100 iterations or when centres move < 0.2; 10 attempts, k-means++ start);
every pixel is replaced by its cluster centre: centers[labels].reshape(image shape).
"""
import sys
import cv2
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
K = int(sys.argv[2]) if len(sys.argv) > 2 else 4
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
pixels = np.float32(img.reshape(-1, 3))
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
compactness, labels, centers = cv2.kmeans(pixels, K, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
quant = np.uint8(centers)[labels.ravel()].reshape(img.shape)
share = np.bincount(labels.ravel(), minlength=K) / labels.size
for c, s in sorted(zip(np.uint8(centers).tolist(), share), key=lambda t: -t[1]):
    print(f'BGR {c}: {100 * s:.1f}%')
cv2.imwrite(f'kmeans_{K}.png', quant)
