"""HOG (Histogram of Oriented Gradients) features of an image

Asks: compute hog features of an image; hog descriptor opencv skimage; histogram of oriented gradients code
Run: python hog.py <image>

How it works: gradients (Sobel) -> per 8x8-pixel cell a 9-bin histogram of gradient orientation (0-180
degrees) weighted by magnitude -> histograms of 2x2 cells (a block) are normalised together (robust to
lighting) -> all blocks concatenated = the feature vector. For a 64x128 window: 7x15 blocks x 36 = 3780 values.
OpenCV: cv2.HOGDescriptor(winSize, blockSize, blockStride, cellSize, nbins).compute(gray)
scikit-image: skimage.feature.hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=True)
"""
import sys
import cv2
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
if gray is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
win = cv2.resize(gray, (64, 128))                       # the classic person-detector window
hog = cv2.HOGDescriptor((64, 128), (16, 16), (8, 8), (8, 8), 9)
feat = hog.compute(win).ravel()
print(f'HOG feature vector: {feat.shape[0]} values (min {feat.min():.3f}, max {feat.max():.3f})')
gx, gy = cv2.Sobel(win, cv2.CV_32F, 1, 0), cv2.Sobel(win, cv2.CV_32F, 0, 1)
mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
hist, _ = np.histogram(ang[:8, :8] % 180, bins=9, range=(0, 180), weights=mag[:8, :8])
print('first cell 9-bin orientation histogram:', hist.round(1).tolist())
