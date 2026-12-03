"""Image pyramids: Gaussian (pyrDown/pyrUp) and Laplacian pyramid

Asks: image pyramid with pyrDown and pyrUp; gaussian pyramid; laplacian pyramid; multi resolution image
Run: python pyramid.py <image> [levels]

How it works: cv2.pyrDown blurs with a 5x5 Gaussian and drops every second row/column (half size);
cv2.pyrUp doubles the size and blurs, but cannot bring the lost detail back. Laplacian level i =
G_i - pyrUp(G_{i+1}): the detail lost between two levels. Adding the levels back up rebuilds the image exactly.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
levels = int(sys.argv[2]) if len(sys.argv) > 2 else 3
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
G = [img.astype(np.float32)]
for _ in range(levels):
    G.append(cv2.pyrDown(G[-1]))
L = []
for i in range(levels):
    up = cv2.pyrUp(G[i + 1], dstsize=(G[i].shape[1], G[i].shape[0]))
    L.append(G[i] - up)
rec = G[-1]
for i in reversed(range(levels)):
    rec = cv2.pyrUp(rec, dstsize=(L[i].shape[1], L[i].shape[0])) + L[i]
print('Gaussian pyramid sizes:', [g.shape[:2] for g in G])
up_only = cv2.pyrUp(G[1], dstsize=(img.shape[1], img.shape[0]))
print(f'pyrDown then pyrUp loses detail: mean abs error {np.abs(up_only - G[0]).mean():.2f}')
print(f'Laplacian pyramid rebuild: mean abs error {np.abs(rec - G[0]).mean():.4f}')
fig, axes = plt.subplots(2, levels + 1, figsize=(4 * (levels + 1), 7))
for i, g in enumerate(G):
    axes[0, i].imshow(cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)); axes[0, i].set_title(f'G{i} {g.shape[:2]}')
for i, l in enumerate(L):
    axes[1, i].imshow(np.clip(np.abs(l).mean(2) * 4, 0, 255), cmap='gray'); axes[1, i].set_title(f'Laplacian L{i}')
axes[1, levels].imshow(cv2.cvtColor(np.clip(rec, 0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)); axes[1, levels].set_title('Rebuilt')
for ax in axes.ravel():
    ax.axis('off')
plt.tight_layout(); plt.savefig('pyramid.png', dpi=100, bbox_inches='tight'); plt.show()
