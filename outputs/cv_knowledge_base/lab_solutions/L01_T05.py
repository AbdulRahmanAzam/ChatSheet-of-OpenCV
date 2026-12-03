"""Lab 01 Task 5: Advanced Blurring & NumPy ROI Extraction

Run: python L01_T05.py <image>

Approach:
1. Load safely (check None) and convert BGR -> RGB for Matplotlib.
2. cv2.GaussianBlur with a heavy 25x25 kernel (sigma 0 = computed from the kernel size).
3. NumPy slicing img[y0:y0+h, x0:x0+w] with y0 = (H - h) // 2, x0 = (W - w) // 2 cuts the exact centre
   ROI (rows first, then columns).
4. Two subplots side by side, axes off, coloured titles.

Observations:
- The blurred ROI loses fine texture and edges; flat areas look almost the same. A 25x25 kernel averages
  over 625 pixels, so detail smaller than about 12 pixels disappears.
"""
import sys
import cv2
import matplotlib.pyplot as plt

KERNEL = (25, 25)        # heavy blur; must be odd
ROI_SIZE = 100           # side of the square ROI in pixels

path = sys.argv[1] if len(sys.argv) > 1 else 'high_res.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

blurred = cv2.GaussianBlur(img, KERNEL, 0)

h, w = img.shape[:2]
size = min(ROI_SIZE, h, w)
y0, x0 = (h - size) // 2, (w - size) // 2
roi_original = img[y0:y0 + size, x0:x0 + size]
roi_blurred = blurred[y0:y0 + size, x0:x0 + size]
print(f'Image {w}x{h}; centre ROI rows {y0}:{y0 + size}, cols {x0}:{x0 + size}')
print(f'ROI sharpness (Laplacian variance): original {cv2.Laplacian(roi_original, cv2.CV_64F).var():.1f}, '
      f'blurred {cv2.Laplacian(roi_blurred, cv2.CV_64F).var():.1f}')

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(roi_original)
axes[0].set_title('Original centre ROI', fontsize=14, color='navy')
axes[1].imshow(roi_blurred)
axes[1].set_title('Gaussian blurred 25x25 ROI', fontsize=14, color='darkred')
for ax in axes:
    ax.axis('off')
plt.tight_layout()
plt.savefig('L01-T05_result.png', dpi=120, bbox_inches='tight')
plt.show()
