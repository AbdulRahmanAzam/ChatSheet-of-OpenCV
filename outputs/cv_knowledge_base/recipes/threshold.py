"""Thresholding compared: global binary, Otsu and adaptive (mean, Gaussian)

Asks: otsu threshold an image; adaptive thresholding of a scanned document; binary threshold cv2.threshold; adaptivethreshold blocksize c
Run: python threshold.py <image> [blockSize C]

How it works: cv2.threshold(gray, T, 255, THRESH_BINARY) uses one fixed T. With THRESH_OTSU the T passed is
ignored and chosen to minimise the within-class variance of the two classes (best for a bimodal histogram;
it returns the chosen T). cv2.adaptiveThreshold computes T per pixel from its blockSize x blockSize
neighbourhood (mean or Gaussian-weighted) minus C, so uneven lighting (shadows on a page) still works.
blockSize must be odd; larger C = fewer foreground pixels.
"""
import sys
import cv2
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
block = int(sys.argv[2]) if len(sys.argv) > 2 else 11
C = int(sys.argv[3]) if len(sys.argv) > 3 else 2
gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
if gray is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
_, fixed = cv2.threshold(blur, 127, 255, cv2.THRESH_BINARY)
t_otsu, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
mean = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block, C)
gauss = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, C)
print(f'Otsu chose T = {t_otsu:.0f}; adaptive blockSize={block}, C={C}')
cv2.imwrite('otsu.png', otsu); cv2.imwrite('adaptive_gaussian.png', gauss)
items = ((gray, 'Original'), (fixed, 'Binary T=127'), (otsu, f'Otsu T={t_otsu:.0f}'),
         (mean, 'Adaptive mean'), (gauss, 'Adaptive Gaussian'))
fig, axes = plt.subplots(1, 5, figsize=(20, 4))
for ax, (im, t) in zip(axes, items):
    ax.imshow(im, cmap='gray'); ax.set_title(t); ax.axis('off')
plt.tight_layout(); plt.savefig('threshold.png', dpi=100, bbox_inches='tight'); plt.show()
