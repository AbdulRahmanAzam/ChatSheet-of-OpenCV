"""Lab 05 Task 9: Segmenting an Image Using K-Means

Run: python L05_T09.py <colour photo>

Approach (the Lab 05 manual workflow):
1. Load the colour image (converted to RGB for display).
2. Represent the image as pixel feature vectors: img.reshape(-1, 3) -> N x 3 (one row per pixel).
3. Convert to float32 (cv2.kmeans requires it).
4. cv2.kmeans(data, K, None, criteria(EPS + MAX_ITER, 100, 0.2), 10 attempts, KMEANS_PP_CENTERS).
5. Reconstruct: centers (uint8)[labels] reshaped back to the image shape.
6. K = 2, 4, 6. For each K print: clusters, mean colour error vs the original (visual difference),
   colour simplification (unique colours before -> K), and the share + colour of each cluster
   (the major regions).

Observations:
- K=2 splits the scene into roughly light and dark (subject vs background); K=4 separates the main
  objects/materials; K=6 keeps more shading and is close to the original with only six colours.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

KS = (2, 4, 6)
CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)

path = sys.argv[1] if len(sys.argv) > 1 else 'wildlife.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
pixels = np.float32(rgb.reshape(-1, 3))
unique = len(np.unique(rgb.reshape(-1, 3), axis=0))
print(f'{pixels.shape[0]} pixel vectors, {unique} distinct colours in the original')

cv2.setRNGSeed(0)
results = {}
for k in KS:
    compactness, labels, centers = cv2.kmeans(pixels, k, None, CRITERIA, 10, cv2.KMEANS_PP_CENTERS)
    centers = np.uint8(centers)
    seg = centers[labels.flatten()].reshape(rgb.shape)
    results[k] = seg
    err = np.abs(seg.astype(int) - rgb.astype(int)).mean()
    share = np.bincount(labels.flatten(), minlength=k) / labels.size
    print(f'\nK={k}: clusters {k}, mean colour error {err:.1f}, colours {unique} -> {k} '
          f'({100 * (1 - k / unique):.2f}% fewer), compactness {compactness:.3g}')
    for i in np.argsort(-share):
        print(f'   cluster {i}: {100 * share[i]:5.1f}% of pixels, RGB {tuple(int(v) for v in centers[i])}')

fig, axes = plt.subplots(1, 4, figsize=(22, 5.5))
axes[0].imshow(rgb); axes[0].set_title('Original')
for ax, k in zip(axes[1:], KS):
    ax.imshow(results[k]); ax.set_title(f'K = {k}')
for ax in axes:
    ax.axis('off')
plt.tight_layout()
plt.savefig('L05-T09_result.png', dpi=100, bbox_inches='tight')
plt.show()
