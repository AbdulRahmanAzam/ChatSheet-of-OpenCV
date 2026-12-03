"""Lab 05 Task 6: Segmenting a Region Inside a Medical Image (Region Growing)

Run: python L05_T06.py <brain MRI> [x1 y1 x2 y2]     (optional seeds as pixel coordinates)

Approach:
1. Load as grayscale and apply a 5x5 median blur (MRI speckle would stop the growth early).
2. Seeds: given on the command line, or chosen automatically - seed A at the centre of the brightest
   region (e.g. a bright lesion), seed B at a mid-intensity tissue point inside the head.
3. Region growing (breadth-first, 4-connected): start at the seed; a neighbour joins the region if
   |I(neighbour) - I(seed)| <= T. Repeat until no new pixel joins. Output is a binary mask.
4. Thresholds T = 10, 25, 40 for both seeds: 6 masks, areas printed.

Answers:
- Why the seed matters: region growing only collects pixels that are (a) connected to the seed and
  (b) similar to the seed's intensity. A seed inside a bright lesion grows over the lesion and stops at
  its darker border; a seed in normal tissue uses a different reference intensity and a different
  connected area, so it grows over the surrounding tissue instead. A seed on noise or on an edge pixel
  gives a tiny or leaking region. The seed decides both WHAT intensity counts as "similar" and WHERE the
  growth can reach.
- Threshold: small T stops early (holes, under-segmentation); large T leaks through weak boundaries into
  neighbouring structures (over-segmentation).
"""
import sys
from collections import deque
import cv2
import numpy as np
import matplotlib.pyplot as plt

THRESHOLDS = (10, 25, 40)


def region_grow(gray, seed, T):
    h, w = gray.shape
    x0, y0 = seed
    ref = int(gray[y0, x0])
    mask = np.zeros((h, w), np.uint8)
    mask[y0, x0] = 255
    q = deque([(x0, y0)])
    while q:
        x, y = q.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and not mask[ny, nx] and abs(int(gray[ny, nx]) - ref) <= T:
                mask[ny, nx] = 255
                q.append((nx, ny))
    return mask


def auto_seeds(gray):
    head = gray > max(20, np.percentile(gray, 30))
    bright = np.uint8(gray >= np.percentile(gray[head], 99)) * 255
    n, labels, stats, cents = cv2.connectedComponentsWithStats(bright)
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) if n > 1 else 0
    ys, xs = np.nonzero(labels == big)
    i = np.argmin((xs - cents[big][0]) ** 2 + (ys - cents[big][1]) ** 2)       # pixel of the blob nearest its centre
    seed_a = (int(xs[i]), int(ys[i]))
    inner = cv2.erode(np.uint8(head) * 255, np.ones((15, 15), np.uint8)) > 0
    med = np.median(gray[inner])
    ys, xs = np.nonzero(inner & (np.abs(gray.astype(int) - med) < 5))
    j = np.argmin((xs - gray.shape[1] / 2) ** 2 + (ys - gray.shape[0] / 2) ** 2)
    return seed_a, (int(xs[j]), int(ys[j]))


path = sys.argv[1] if len(sys.argv) > 1 else 'brain_mri.png'
gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
if gray is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
gray = cv2.medianBlur(gray, 5)
seeds = [tuple(map(int, sys.argv[2:4])), tuple(map(int, sys.argv[4:6]))] if len(sys.argv) >= 6 else list(auto_seeds(gray))

print(f'{"seed (x, y)":<16}{"intensity":>10}' + ''.join(f'{"T=" + str(t):>10}' for t in THRESHOLDS))
masks = {}
for s in seeds:
    row = [region_grow(gray, s, t) for t in THRESHOLDS]
    masks[s] = row
    print(f'{str(s):<16}{gray[s[1], s[0]]:>10}' + ''.join(f'{int((m > 0).sum()):>10}' for m in row))

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
for r, s in enumerate(seeds):
    axes[r, 0].imshow(gray, cmap='gray'); axes[r, 0].plot(*s, 'r+', ms=18, mew=3)
    axes[r, 0].set_title(f'Seed {"AB"[r]} at {s}, I={gray[s[1], s[0]]}')
    for c, (t, m) in enumerate(zip(THRESHOLDS, masks[s])):
        overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        overlay[m > 0] = (0.5 * overlay[m > 0] + [0, 127, 0]).astype(np.uint8)
        axes[r, c + 1].imshow(overlay); axes[r, c + 1].set_title(f'Seed {"AB"[r]}, T={t}: {int((m > 0).sum())} px')
for ax in axes.flat:
    ax.axis('off')
plt.tight_layout()
plt.savefig('L05-T06_result.png', dpi=100, bbox_inches='tight')
plt.show()
cv2.imwrite('L05-T06_mask.png', masks[seeds[0]][1])
