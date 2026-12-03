"""Lab 05 Task 1: Automated Inspection of a Document Under Uneven Lighting

Run: python L05_T01.py <document photo>

Approach:
1. Load the image in grayscale.
2. Global thresholding at three values T1, T2, T3 (THRESH_BINARY_INV, so text = white). The values are
   placed relative to the image's own brightness range (25th, 45th and 65th percentile) so the script
   works on any photo; the chosen numbers are printed.
3. Adaptive thresholding (Gaussian, blockSize 21, C 7): each pixel is compared with the weighted mean of
   its 21x21 neighbourhood minus C.
4. Compare: the "best" global value is the one whose mask has the fewest large white blobs (dark paper
   wrongly marked as text); regions where global fails are shown in red on the photo (pixels where the best
   global mask and the adaptive mask disagree).
5. Final choice: adaptive Gaussian, blockSize 21, C 7 (the most usable mask), saved separately.

Answers:
- Why a single threshold struggles: with uneven light the same paper has different gray values on the
  bright and dark sides. A low T loses text on the bright side (text there is brighter than T) and a high
  T marks the whole dark side as text. Adaptive thresholding uses a local reference (the neighbourhood
  mean), so it follows the illumination change.
- Regions that fail: the shadowed side and corners of the page (become solid white blobs with a high T) and
  the bright side (characters break or vanish with a low T).
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

BLOCK, C = 21, 7


def big_blob_area(mask, min_area=2000):
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    return int(sum(a for a in stats[1:, cv2.CC_STAT_AREA] if a > min_area))


path = sys.argv[1] if len(sys.argv) > 1 else 'document.jpg'
gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
if gray is None:
    print(f'Error: could not load {path}')
    sys.exit(1)

T = [int(np.percentile(gray, q)) for q in (25, 45, 65)]
globals_ = {t: cv2.threshold(gray, t, 255, cv2.THRESH_BINARY_INV)[1] for t in T}
adaptive = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, BLOCK, C)

print(f'{"mask":<26}{"white %":>9}{"blob area (>2000px)":>22}')
for t, m in globals_.items():
    print(f'{"global T=" + str(t):<26}{100 * (m > 0).mean():9.1f}{big_blob_area(m):22d}')
print(f'{"adaptive G " + str(BLOCK) + "/C" + str(C):<26}{100 * (adaptive > 0).mean():9.1f}{big_blob_area(adaptive):22d}')

# best global = least wrongly-filled area while still keeping text (white % above 3)
best_t = min((t for t in T if (globals_[t] > 0).mean() > 0.03), key=lambda t: big_blob_area(globals_[t]), default=T[0])
disagree = cv2.bitwise_xor(globals_[best_t], adaptive)
disagree = cv2.morphologyEx(disagree, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
failure = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
failure[disagree > 0] = (0, 0, 255)
h, w = gray.shape
quad = {name: disagree[ys, xs].mean() / 2.55 for name, ys, xs in
        [('top-left', slice(0, h // 2), slice(0, w // 2)), ('top-right', slice(0, h // 2), slice(w // 2, w)),
         ('bottom-left', slice(h // 2, h), slice(0, w // 2)), ('bottom-right', slice(h // 2, h), slice(w // 2, w))]}
print(f'Best global threshold: T={best_t}. Where it disagrees with adaptive (% of quadrant): '
      + ', '.join(f'{k} {v:.1f}' for k, v in quad.items()))
print(f'Selected parameters: adaptive Gaussian, blockSize={BLOCK}, C={C}')
cv2.imwrite('L05-T01_final_mask.png', 255 - adaptive)     # black text on white, like a scanned page

panels = [(gray, 'Original')] + [(m, f'Global T{i + 1} = {t}') for i, (t, m) in enumerate(globals_.items())] + \
         [(adaptive, f'Adaptive Gaussian ({BLOCK}, C={C})'), (failure, f'Global T={best_t} fails (red)')]
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
for ax, (im, t) in zip(axes.flat, panels):
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im.ndim == 3 else im, cmap='gray'); ax.set_title(t); ax.axis('off')
plt.tight_layout()
plt.savefig('L05-T01_result.png', dpi=100, bbox_inches='tight')
plt.show()
