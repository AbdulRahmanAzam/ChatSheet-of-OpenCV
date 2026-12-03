"""Gabor filter bank for texture: several orientations

Asks: apply gabor filters at several orientations for texture; gabor filter bank; cv2.getGaborKernel texture features
Run: python gabor.py <image>

How it works: a Gabor kernel is a sinusoid under a Gaussian; it responds to stripes/edges at one orientation
theta and one wavelength lambd. cv2.getGaborKernel((ksize, ksize), sigma, theta, lambd, gamma, psi) builds it,
cv2.filter2D applies it. A bank of 4-8 orientations (x 2-3 wavelengths) gives a texture feature vector:
mean and std of each response.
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
g = gray.astype(np.float32) / 255
thetas = np.arange(0, np.pi, np.pi / 4)                 # 0, 45, 90, 135 degrees
responses, feats = [], []
for th in thetas:
    k = cv2.getGaborKernel((21, 21), sigma=4.0, theta=th, lambd=10.0, gamma=0.5, psi=0)
    k /= np.abs(k).sum()
    r = cv2.filter2D(g, cv2.CV_32F, k)
    responses.append(np.abs(r))
    feats += [float(np.abs(r).mean()), float(r.std())]
    print(f'theta {np.degrees(th):5.1f} deg: mean |response| {np.abs(r).mean():.4f}, std {r.std():.4f}')
print('texture feature vector (mean, std per orientation):', np.round(feats, 4).tolist())
fig, axes = plt.subplots(1, 5, figsize=(20, 4))
axes[0].imshow(gray, cmap='gray'); axes[0].set_title('Original')
for ax, r, th in zip(axes[1:], responses, thetas):
    ax.imshow(r, cmap='gray'); ax.set_title(f'Gabor theta={np.degrees(th):.0f}')
for ax in axes:
    ax.axis('off')
plt.tight_layout(); plt.savefig('gabor.png', dpi=100, bbox_inches='tight'); plt.show()
