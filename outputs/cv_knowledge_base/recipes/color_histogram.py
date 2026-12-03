"""Colour (B, G, R) and grayscale histograms of an image with cv2.calcHist

Asks: plot the color histogram of an image; histogram of each channel calchist; grayscale histogram plot
Run: python color_histogram.py <image>

How it works: cv2.calcHist([img], [channel], None, [256], [0, 256]) counts how many pixels have each value
0-255 in one channel (index 0 = B, 1 = G, 2 = R for an OpenCV image). Pass a mask (uint8, 255 = use) instead
of None to count only a region. np.histogram(gray.ravel(), 256, (0, 256)) gives the same counts.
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
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); axes[0].set_title('Image'); axes[0].axis('off')
for i, col in enumerate(('b', 'g', 'r')):
    hist = cv2.calcHist([img], [i], None, [256], [0, 256])
    axes[1].plot(hist, color=col, label=col.upper())
    print(f'{col.upper()}: peak at {int(hist.argmax())}, mean {img[:, :, i].mean():.1f}')
axes[1].set_title('Colour histogram'); axes[1].set_xlim([0, 256]); axes[1].legend()
axes[2].plot(cv2.calcHist([gray], [0], None, [256], [0, 256]), color='k')
axes[2].set_title('Grayscale histogram'); axes[2].set_xlim([0, 256])
for ax in axes[1:]:
    ax.set_xlabel('Pixel value'); ax.set_ylabel('Number of pixels')
plt.tight_layout(); plt.savefig('histogram.png', dpi=100, bbox_inches='tight'); plt.show()
