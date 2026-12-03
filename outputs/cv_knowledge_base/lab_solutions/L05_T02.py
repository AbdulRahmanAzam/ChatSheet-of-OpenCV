"""Lab 05 Task 2: Choosing the Correct Adaptive Threshold Strategy

Run: python L05_T02.py <same unevenly lit document as Task 1>

Approach:
1. Grid: blockSize in (5, 21, 61) x C in (2, 7, 15) x method in (MEAN_C, GAUSSIAN_C) = 18 results.
2. For each result measure: noise = number of tiny specks (< 15 px components), broken text = number of
   mid-size components (text strokes split into pieces raise it), white % (how much is marked as text).
3. Show the original plus 6 representative results (small/medium/large block at C=7 for both methods) and
   print the full table.

Answers:
- Neighbourhood too small (blockSize 5): the local mean is computed inside the strokes, so thick
  characters become hollow outlines and paper texture turns into speckle noise.
- Neighbourhood too large (61): the local mean follows the lighting less closely, so shadows and the darker
  edge of the page start turning into blobs and thin strokes get thicker - it behaves more like a global
  threshold.
- Increasing C: the threshold becomes (mean - C), stricter, so speckle and background noise disappear;
  too large a C thins strokes until characters break.
- Cleanest: a block large enough to contain whole characters plus surrounding paper (21-61 px for a
  typical phone photo) with C around 7; the script picks the exact combination from the table and prints it.
- Mean vs Gaussian: Gaussian weights the centre more, giving slightly smoother edges and less speckle on
  the same settings; on this kind of document Gaussian is usually the better choice (see the noise column).
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

BLOCKS, CS = (5, 21, 61), (2, 7, 15)
METHODS = {'Mean': cv2.ADAPTIVE_THRESH_MEAN_C, 'Gaussian': cv2.ADAPTIVE_THRESH_GAUSSIAN_C}


def measure(mask):
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    areas = stats[1:, cv2.CC_STAT_AREA]
    return int((areas < 15).sum()), int(((areas >= 15) & (areas < 200)).sum()), 100 * (mask > 0).mean()


path = sys.argv[1] if len(sys.argv) > 1 else 'document.jpg'
gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
if gray is None:
    print(f'Error: could not load {path}')
    sys.exit(1)

results = {}
print(f'{"method":<9}{"block":>6}{"C":>4}{"specks<15px":>13}{"pieces 15-200px":>17}{"white %":>9}')
for mname, m in METHODS.items():
    for b in BLOCKS:
        for c in CS:
            mask = cv2.adaptiveThreshold(gray, 255, m, cv2.THRESH_BINARY_INV, b, c)
            results[(mname, b, c)] = mask
            s, p, wpct = measure(mask)
            print(f'{mname:<9}{b:>6}{c:>4}{s:>13}{p:>17}{wpct:>9.1f}')

best = min(results, key=lambda k: measure(results[k])[0] + 0.5 * abs(measure(results[k])[2] - 12))
print(f'Cleanest by the table (fewest specks, about 12% text): {best[0]}, blockSize={best[1]}, C={best[2]}')
for mname in METHODS:
    print(f'{mname}: total specks over all settings = {sum(measure(results[k])[0] for k in results if k[0] == mname)}')

shown = [(gray, 'Original')] + [(results[(m, b, 7)], f'{m}, block={b}, C=7') for m in METHODS for b in BLOCKS] + \
        [(results[best], f'Chosen: {best[0]}, block={best[1]}, C={best[2]}')]
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
for ax, (im, t) in zip(axes.flat, shown):
    ax.imshow(im, cmap='gray'); ax.set_title(t, fontsize=11); ax.axis('off')
plt.tight_layout()
plt.savefig('L05-T02_result.png', dpi=100, bbox_inches='tight')
plt.show()
