"""Lab 05 Task 5: Detecting the Boundary of a Manufactured Part (Canny)

Run: python L05_T05.py <object image>

Approach:
1. Grayscale + Gaussian blur 5x5 (Canny's gradient is very sensitive to pixel noise).
2. Canny with three threshold pairs, the low threshold fixed (LOW = 50) and the high threshold raised:
   (50, 100), (50, 200), (50, 300).
3. Hysteresis: pixels with gradient > high are strong edges; between low and high are weak edges that are
   kept only if connected to a strong edge; below low are discarded.
4. A colour map of the gradient magnitude shows strong (red, > high), weak (yellow, between) pixels for the
   middle pair. Edge pixels and the number of separate edge pieces are printed per pair.

Answers:
- Strong edges: the outer boundary of the part against the background (high contrast) - kept in all
  three results.
- Weak edges: inner details, texture and soft shadows - kept only when they connect to strong edges.
- Missing edges: low-contrast boundary sections disappear as the high threshold rises (the contour breaks
  into pieces: fewer edge pixels).
- Unwanted edges: texture, reflections and noise with a low high-threshold.
- Changing the thresholds: raising HIGH removes weak/unwanted edges but starts breaking the true boundary;
  lowering LOW lets more weak pixels join existing strong edges, closing gaps but also extending noise
  edges. A good pair keeps the boundary closed with little clutter (typically high about 2-3x low).
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

LOW = 50
HIGHS = (100, 200, 300)

path = sys.argv[1] if len(sys.argv) > 1 else 'part.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)

edges = {}
print(f'{"low/high":<10}{"edge px":>9}{"pieces":>8}')
for high in HIGHS:
    e = cv2.Canny(gray, LOW, high)
    edges[high] = e
    pieces = cv2.connectedComponents(e, connectivity=8)[0] - 1
    print(f'{f"{LOW}/{high}":<10}{int((e > 0).sum()):9d}{pieces:8d}')

gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
mag = np.hypot(gx, gy)
mid = HIGHS[1]
strength = np.zeros((*gray.shape, 3), np.uint8)
strength[(mag > LOW) & (mag <= mid)] = (255, 255, 0)     # weak (RGB yellow)
strength[mag > mid] = (255, 0, 0)                        # strong (RGB red)
lost = (edges[HIGHS[0]] > 0) & (edges[HIGHS[2]] == 0)
print(f'Edge pixels lost when high goes {HIGHS[0]} -> {HIGHS[2]}: {int(lost.sum())}')

panels = [(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), 'Original')] + \
         [(edges[h], f'Canny low={LOW}, high={h}') for h in HIGHS] + \
         [(strength, f'Gradient: strong > {mid} (red), weak (yellow)')]
fig, axes = plt.subplots(1, 5, figsize=(24, 5))
for ax, (im, t) in zip(axes, panels):
    ax.imshow(im, cmap='gray'); ax.set_title(t, fontsize=12); ax.axis('off')
plt.tight_layout()
plt.savefig('L05-T05_result.png', dpi=100, bbox_inches='tight')
plt.show()
