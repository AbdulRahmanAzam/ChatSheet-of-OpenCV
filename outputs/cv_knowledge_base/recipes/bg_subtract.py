"""Background subtraction on a video with MOG2 (moving objects as a foreground mask)

Asks: background subtraction mog2 video; separate moving people from background; foreground mask video
Run: python bg_subtract.py <video file or 0>     (q quits; CVASSIST_HEADLESS=1 = no window, 100 frames)

How it works: MOG2 models every pixel as a mixture of Gaussians learned over the last `history` frames;
pixels that do not fit become foreground (255), detected shadows get 127 (threshold at 200 to drop them).
Opening removes noise; contours of the mask give the moving objects' boxes. A static camera is required.
"""
import os
import sys
import cv2
import numpy as np

HEADLESS = os.environ.get('CVASSIST_HEADLESS') == '1'
source = sys.argv[1] if len(sys.argv) > 1 else '0'
cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
if not cap.isOpened():
    print(f'Error: could not open {source}')
    sys.exit(1)
bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=True)
n, last = 0, None
while True:
    ok, frame = cap.read()
    if not ok:
        break
    fg = cv2.threshold(bg.apply(frame), 200, 255, cv2.THRESH_BINARY)[1]
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    boxes = [cv2.boundingRect(c) for c in cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
             if cv2.contourArea(c) > 300]
    for x, y, w, h in boxes:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    n += 1
    last = (frame, fg)
    if HEADLESS:
        if n >= 100:
            break
        continue
    cv2.imshow('frame', frame); cv2.imshow('foreground mask', fg)
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break
cap.release()
if not HEADLESS:
    cv2.destroyAllWindows()
print(f'{n} frames; moving objects in the last frame: {len(boxes) if n else 0}')
if last:
    cv2.imwrite('bg_frame.jpg', last[0]); cv2.imwrite('bg_mask.png', last[1])
