"""Convolution types in NumPy: valid (no padding), same (zero padding) and strided convolution

Asks: implement valid convolution, same convolution and strided convolution using numpy; convolution with zero padding; convolution with stride 2; 2d convolution from scratch
Run: python conv_types.py <image>

How it works: slide a flipped kernel over the image and sum the products. Valid: only where the kernel fits
fully, output (H-k+1) x (W-k+1). Same: zero-pad by k//2 first, output H x W. Stride s: move s pixels each
step, output floor((H-k)/s)+1. cv2.filter2D does correlation with border replication, so the same-size result
matches only inside the image (checked below).
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt


def conv2d(img, kernel, padding=0, stride=1):
    k = np.flipud(np.fliplr(kernel))                    # convolution flips the kernel
    if padding:
        img = np.pad(img, padding, mode='constant')     # zero padding
    kh, kw = k.shape
    oh = (img.shape[0] - kh) // stride + 1
    ow = (img.shape[1] - kw) // stride + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            y, x = i * stride, j * stride
            out[i, j] = (img[y:y + kh, x:x + kw] * k).sum()
    return out


path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
if gray is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
gray = cv2.resize(gray, (160, int(160 * gray.shape[0] / gray.shape[1]))).astype(np.float64)
kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float64)     # Sobel x
valid = conv2d(gray, kernel)
same = conv2d(gray, kernel, padding=1)
strided = conv2d(gray, kernel, stride=2)
print(f'input {gray.shape}, kernel 3x3')
print(f'valid   (no padding): {valid.shape}')
print(f'same    (zero pad 1): {same.shape}')
print(f'stride 2 (valid):     {strided.shape}')
ref = cv2.filter2D(gray, -1, cv2.flip(kernel, -1))     # filter2D correlates, so flip for convolution
print('same matches cv2.filter2D inside the border:', np.allclose(same[1:-1, 1:-1], ref[1:-1, 1:-1]))
fig, axes = plt.subplots(1, 4, figsize=(18, 4))
for ax, im, t in zip(axes, (gray, valid, same, strided), ('Input', f'Valid {valid.shape}', f'Same {same.shape}',
                                                          f'Stride 2 {strided.shape}')):
    ax.imshow(im, cmap='gray'); ax.set_title(t)
plt.tight_layout(); plt.savefig('conv_types.png', dpi=100, bbox_inches='tight'); plt.show()
