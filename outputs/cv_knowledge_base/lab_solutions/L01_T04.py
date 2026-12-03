"""Lab 01 Task 4: Interactive Geometry & Blank Canvas

Run: python L01_T04.py

Approach:
1. np.zeros((H, W, 3), np.uint8) is a black BGR canvas.
2. Draw 5 filled concentric circles from the largest to the smallest, alternating two colours, so each
   smaller circle paints over the centre of the previous one (a target board).
3. The outermost circle of radius R at (cx, cy) fits exactly in the square (cx-R, cy-R) .. (cx+R, cy+R):
   draw it with cv2.rectangle.
4. Print the canvas centre. With W = H = 600 the centre pixel is (300, 300) in OpenCV's (x, y) order;
   the exact geometric centre of a 600-pixel-wide grid of pixel centres is (299.5, 299.5).
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt

H, W = 600, 600
N_CIRCLES = 5
COLORS = [(0, 0, 255), (255, 255, 255)]        # BGR red / white, alternating

canvas = np.zeros((H, W, 3), dtype=np.uint8)
cx, cy = W // 2, H // 2
r_max = int(min(W, H) * 0.4)
step = r_max // N_CIRCLES
for i in range(N_CIRCLES):
    radius = r_max - i * step                   # largest first
    cv2.circle(canvas, (cx, cy), radius, COLORS[i % 2], thickness=-1, lineType=cv2.LINE_AA)
    print(f'circle {i + 1}: radius {radius}px, colour {"red" if i % 2 == 0 else "white"}')

top_left, bottom_right = (cx - r_max, cy - r_max), (cx + r_max, cy + r_max)
cv2.rectangle(canvas, top_left, bottom_right, (0, 255, 0), 3)
cv2.drawMarker(canvas, (cx, cy), (255, 0, 0), cv2.MARKER_CROSS, 20, 2)

print(f'Canvas size: {W}x{H}')
print(f'Centre pixel (x, y): ({cx}, {cy});  exact geometric centre: ({(W - 1) / 2}, {(H - 1) / 2})')
print(f'Bounding box of the outermost circle: {top_left} to {bottom_right}')

plt.figure(figsize=(6, 6))
plt.imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
plt.title('Target board with bounding box', fontsize=14)
plt.axis('off')
plt.savefig('L01-T04_result.png', dpi=120, bbox_inches='tight')
plt.show()
