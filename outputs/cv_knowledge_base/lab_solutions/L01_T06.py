"""Lab 01 Task 6: Alpha Blending & Typography

Run: python L01_T06.py <image>

Approach:
1. Copy the image and paint a solid blue rectangle over its bottom 20% (rows from 0.8*H to H).
2. cv2.addWeighted(overlay, ALPHA, image, 1 - ALPHA, 0) mixes the two: every pixel becomes
   ALPHA*overlay + (1-ALPHA)*image, so the band is semi-transparent and the photo shows through.
3. cv2.putText writes the caption inside the band; its size is measured with cv2.getTextSize so it is
   centred vertically and scaled to the image width.
"""
import sys
import cv2
import matplotlib.pyplot as plt

ALPHA = 0.5                      # 0 = invisible band, 1 = solid band
BAND_COLOR = (255, 0, 0)         # blue in BGR
TITLE = 'Computer Vision Lab 01'

path = sys.argv[1] if len(sys.argv) > 1 else 'photo.jpg'
image = cv2.imread(path)
if image is None:
    print(f'Error: could not load {path}')
    sys.exit(1)

h, w = image.shape[:2]
top = int(h * 0.8)
overlay = image.copy()
cv2.rectangle(overlay, (0, top), (w, h), BAND_COLOR, thickness=-1)
blended = cv2.addWeighted(overlay, ALPHA, image, 1 - ALPHA, 0)

font = cv2.FONT_HERSHEY_SIMPLEX
scale = max(0.5, w / 700)
thick = max(1, int(scale * 2))
(tw, th), _ = cv2.getTextSize(TITLE, font, scale, thick)
x = max(10, (w - tw) // 2)
y = top + (h - top + th) // 2
cv2.putText(blended, TITLE, (x, y), font, scale, (255, 255, 255), thick, cv2.LINE_AA)
print(f'Band rows {top}..{h} ({h - top} px = 20% of {h}); alpha {ALPHA}; text at ({x}, {y})')

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)); axes[0].set_title('Original', fontsize=13)
axes[1].imshow(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)); axes[1].set_title('Semi-transparent caption', fontsize=13)
for ax in axes:
    ax.axis('off')
plt.tight_layout()
plt.savefig('L01-T06_result.png', dpi=120, bbox_inches='tight')
plt.show()
