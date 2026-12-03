"""Morphological operations: erosion, dilation, opening, closing, gradient

Asks: morphological opening and closing on a binary image; erode and dilate a mask; remove small noise with morphology
Run: python morphology.py <image> [kernel size]

How it works (on a binary mask, white = object): erosion shrinks objects (a pixel stays only if the whole
kernel fits), dilation grows them. Opening = erode then dilate: removes small white specks, keeps big shapes.
Closing = dilate then erode: fills small black holes and gaps. Gradient = dilation - erosion = outline.
Kernel: cv2.getStructuringElement(cv2.MORPH_ELLIPSE / MORPH_RECT, (k, k)); iterations repeats the operation.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
k = int(sys.argv[2]) if len(sys.argv) > 2 else 5
gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
if gray is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
_, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
if (mask > 0).mean() > 0.5:                                    # make the objects white
    mask = cv2.bitwise_not(mask)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
ops = {'Binary (Otsu)': mask,
       'Erosion': cv2.erode(mask, kernel, iterations=1),
       'Dilation': cv2.dilate(mask, kernel, iterations=1),
       'Opening': cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel),
       'Closing': cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel),
       'Gradient': cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, kernel)}
fig, axes = plt.subplots(1, len(ops), figsize=(4 * len(ops), 4))
for ax, (t, im) in zip(axes, ops.items()):
    n = cv2.connectedComponents(im)[0] - 1
    print(f'{t:14s} white {100 * (im > 0).mean():5.1f}%   blobs {n}')
    ax.imshow(im, cmap='gray'); ax.set_title(t); ax.axis('off')
plt.tight_layout(); plt.savefig('morphology.png', dpi=100, bbox_inches='tight'); plt.show()
