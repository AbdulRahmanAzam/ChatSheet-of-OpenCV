"""Convert an image from BGR to HSV and look at the H, S and V channels

Asks: convert an image to hsv color space; bgr to hsv and show channels; cv2.cvtColor COLOR_BGR2HSV
Run: python hsv.py <image>

How it works: cv2.imread gives BGR; cv2.cvtColor(img, cv2.COLOR_BGR2HSV) gives Hue (colour, 0-179 in
OpenCV: degrees / 2), Saturation (0-255, colour purity) and Value (0-255, brightness). Hue does not change
much with lighting, so colour masks are made in HSV (see "inRange HSV mask"). Back: COLOR_HSV2BGR.
"""
import sys
import cv2
import matplotlib.pyplot as plt

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
h, s, v = cv2.split(hsv)
for name, ch in (('H', h), ('S', s), ('V', v)):
    print(f'{name}: min {ch.min()}, max {ch.max()}, mean {ch.mean():.1f}')
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); axes[0].set_title('Original (RGB)')
for ax, ch, t, cmap in zip(axes[1:], (h, s, v), ('Hue (0-179)', 'Saturation', 'Value'), ('hsv', 'gray', 'gray')):
    ax.imshow(ch, cmap=cmap); ax.set_title(t)
for ax in axes:
    ax.axis('off')
plt.tight_layout()
plt.savefig('hsv_channels.png', dpi=100, bbox_inches='tight')
plt.show()
