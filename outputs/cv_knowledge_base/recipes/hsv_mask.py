"""Colour mask with cv2.inRange in HSV (keep only red / blue / green / yellow objects)

Asks: create a mask for red pixels using inrange hsv; keep only blue objects hsv range; color segmentation mask
Run: python hsv_mask.py <image> [red|orange|yellow|green|blue]

How it works: convert BGR -> HSV, cv2.inRange(hsv, lower, upper) gives 255 where all three channels are in
range; cv2.bitwise_and(img, img, mask=mask) keeps the coloured pixels. Red sits at both ends of the hue
circle (0-10 and 170-179) so it needs two ranges joined with OR. S and V minimums reject grey and dark pixels.
An opening removes speckle.
"""
import sys
import cv2
import numpy as np

RANGES = {'red': [((0, 100, 70), (10, 255, 255)), ((170, 100, 70), (179, 255, 255))],
          'orange': [((10, 100, 70), (22, 255, 255))],
          'yellow': [((22, 100, 70), (35, 255, 255))],
          'green': [((36, 70, 50), (85, 255, 255))],
          'blue': [((95, 80, 50), (130, 255, 255))]}

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
colour = (sys.argv[2] if len(sys.argv) > 2 else 'red').lower()
img = cv2.imread(path)
if img is None or colour not in RANGES:
    print(f'Error: could not load {path} or unknown colour {colour} ({list(RANGES)})')
    sys.exit(1)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
mask = np.zeros(img.shape[:2], np.uint8)
for lo, hi in RANGES[colour]:
    mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
result = cv2.bitwise_and(img, img, mask=mask)
print(f'{colour}: {100 * (mask > 0).mean():.1f}% of the pixels')
cv2.imwrite(f'{colour}_mask.png', mask)
cv2.imwrite(f'{colour}_only.png', result)
