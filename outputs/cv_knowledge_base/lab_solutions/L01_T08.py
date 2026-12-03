"""Lab 01 Task 8: Masking with Bitwise Logic

Run: python L01_T08.py <first image> <second image>

Approach:
1. Load both images and resize them to exactly 500x500 so the pixel-wise operations line up.
2. Mask: black 500x500 single-channel image with a thick filled white polygon (a hexagon) in the centre.
3. cv2.bitwise_and(img1, img1, mask=mask) keeps image 1 only inside the polygon.
4. cv2.bitwise_not(mask) flips the mask; bitwise_and with it keeps image 2 only outside the polygon.
5. cv2.bitwise_or joins the two parts (they never overlap, so OR is the same as adding them).
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

SIZE = (500, 500)            # (width, height) for cv2.resize

p1 = sys.argv[1] if len(sys.argv) > 1 else 'image1.jpg'
p2 = sys.argv[2] if len(sys.argv) > 2 else 'image2.jpg'
img1, img2 = cv2.imread(p1), cv2.imread(p2)
for p, im in [(p1, img1), (p2, img2)]:
    if im is None:
        print(f'Error: could not load {p}')
        sys.exit(1)
img1, img2 = cv2.resize(img1, SIZE), cv2.resize(img2, SIZE)

mask = np.zeros(SIZE[::-1], dtype=np.uint8)
cx, cy, r = SIZE[0] // 2, SIZE[1] // 2, 170
hexagon = np.array([[cx + r * np.cos(a), cy + r * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 7)[:-1]], np.int32)
cv2.fillPoly(mask, [hexagon], 255)

inside = cv2.bitwise_and(img1, img1, mask=mask)
inv_mask = cv2.bitwise_not(mask)
outside = cv2.bitwise_and(img2, img2, mask=inv_mask)
combined = cv2.bitwise_or(inside, outside)
print(f'Both images resized to {SIZE[0]}x{SIZE[1]}; polygon covers {100 * mask.mean() / 255:.1f}% of the frame')

panels = [(img1, 'Image 1'), (img2, 'Image 2'), (mask, 'Mask'), (inside, 'bitwise_and (image 1, mask)'),
          (inv_mask, 'bitwise_not (mask)'), (outside, 'bitwise_and (image 2, inverted)'), (combined, 'bitwise_or result')]
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, (im, t) in zip(axes.flat, panels):
    ax.imshow(im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2RGB), cmap='gray')
    ax.set_title(t, fontsize=11)
for ax in axes.flat:
    ax.axis('off')
plt.tight_layout()
plt.savefig('L01-T08_result.png', dpi=120, bbox_inches='tight')
plt.show()
