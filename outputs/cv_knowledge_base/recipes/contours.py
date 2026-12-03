"""Find and draw contours, with area, perimeter, bounding box and centroid of each object

Asks: find contours and draw them; contour area perimeter bounding box; count objects with findcontours
Run: python contours.py <image> [min_area]

How it works: threshold to a binary mask (objects white), cv2.findContours(mask, RETR_EXTERNAL,
CHAIN_APPROX_SIMPLE) returns the outer boundary of every white blob (RETR_TREE also gives holes and their
hierarchy). Per contour: cv2.contourArea, cv2.arcLength(c, True), cv2.boundingRect, and the centroid from
cv2.moments (cx = m10/m00, cy = m01/m00). Tiny contours are noise: skip them with min_area.
"""
import sys
import cv2

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
MIN_AREA = float(sys.argv[2]) if len(sys.argv) > 2 else 100
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
_, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
if (mask > 0).mean() > 0.5:                     # objects must be white
    mask = cv2.bitwise_not(mask)
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contours = [c for c in contours if cv2.contourArea(c) >= MIN_AREA]
cv2.drawContours(img, contours, -1, (0, 255, 0), 2)
for i, c in enumerate(sorted(contours, key=cv2.contourArea, reverse=True), 1):
    x, y, w, h = cv2.boundingRect(c)
    M = cv2.moments(c)
    cx, cy = int(M['m10'] / M['m00']), int(M['m01'] / M['m00'])
    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 1)
    cv2.putText(img, str(i), (cx - 5, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    if i <= 10:
        print(f'#{i}: area {cv2.contourArea(c):.0f}, perimeter {cv2.arcLength(c, True):.0f}, box ({x}, {y}, {w}, {h}), centre ({cx}, {cy})')
print(f'{len(contours)} objects (area >= {MIN_AREA:.0f})')
cv2.imwrite('contours.png', img)
