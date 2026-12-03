"""Histogram equalization and CLAHE to improve contrast (grayscale and colour)

Asks: histogram equalization of a grayscale image; apply clahe to improve contrast; equalizehist contrast enhancement
Run: python hist_equalize.py <image>

How it works: cv2.equalizeHist maps intensities through the normalised cumulative histogram (CDF), so the
output histogram is spread over 0-255 (global: can over-boost noise and wash out bright areas). CLAHE
(cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))) equalizes small tiles separately and clips each tile
histogram at clipLimit, which limits noise amplification. Colour images: equalize only the L channel of LAB
(or V of HSV), never B, G, R separately (that shifts the colours).
"""
import sys
import cv2
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
eq = cv2.equalizeHist(gray)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
cl = clahe.apply(gray)
lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
lab[:, :, 0] = clahe.apply(lab[:, :, 0])
colour = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
for name, im in (('original', gray), ('equalizeHist', eq), ('CLAHE', cl)):
    print(f'{name:12s} mean {im.mean():6.1f}  std (contrast) {im.std():5.1f}')
cv2.imwrite('equalized.png', eq); cv2.imwrite('clahe.png', cl); cv2.imwrite('clahe_colour.png', colour)
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for c, (im, t) in enumerate(((gray, 'Original'), (eq, 'equalizeHist'), (cl, 'CLAHE'))):
    axes[0, c].imshow(im, cmap='gray'); axes[0, c].set_title(t); axes[0, c].axis('off')
    axes[1, c].hist(im.ravel(), bins=256, range=(0, 256), color='gray'); axes[1, c].set_title(f'{t} histogram')
axes[0, 3].imshow(cv2.cvtColor(colour, cv2.COLOR_BGR2RGB)); axes[0, 3].set_title('CLAHE on L (colour)'); axes[0, 3].axis('off')
axes[1, 3].axis('off')
plt.tight_layout(); plt.savefig('equalization.png', dpi=100, bbox_inches='tight'); plt.show()
