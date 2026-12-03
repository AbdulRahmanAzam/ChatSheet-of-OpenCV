"""Lab 06 Task 8: Smart Security System (objects entering a security zone)

Run: python L06_T08.py <video file or 0 for webcam>

Approach:
1. Security zone: a polygon given as fractions of the frame size (ZONE), drawn in yellow. A student can
   read its corners off one frame and change ZONE.
2. Background model: cv2.createBackgroundSubtractorMOG2 (history 300, varThreshold 25, shadows detected).
   It learns the empty scene and marks pixels that changed (moving or newly placed objects) as foreground;
   shadow pixels (value 127) are removed with a threshold at 200.
3. Clean the mask: median blur + morphological opening + dilation.
4. Boundary detection: cv2.findContours on the mask; contours with area >= MIN_AREA are objects. An object
   is inside the zone when its contour overlaps the zone mask by >= 20% of its area.
5. Alarm: objects in the zone for PERSIST consecutive frames trigger "ALARM" (red border, text, printed
   event with the frame number and time). One-frame flickers do not trigger it.
Headless (CVASSIST_HEADLESS=1): first MAX_FRAMES frames to L06-T08_output.mp4 and snapshots to the png.

Observations:
- Object boundaries are drawn in green outside the zone and red inside it.
- An object that stays still long enough is absorbed into the background model (history); a security
  system would keep the empty-zone reference frame instead (see absdiff with a fixed reference).
"""
import os
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

ZONE = [(0.35, 0.45), (0.65, 0.45), (0.75, 0.95), (0.25, 0.95)]    # polygon, fractions of (w, h)
MIN_AREA = 400           # px; smaller blobs are noise
PERSIST = 3              # frames an object must stay in the zone before the alarm
MAX_FRAMES = 150
HEADLESS = os.environ.get('CVASSIST_HEADLESS') == '1'

source = sys.argv[1] if len(sys.argv) > 1 else 0
cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
if not cap.isOpened():
    print(f'Error: could not open video {source}')
    sys.exit(1)
fps = cap.get(cv2.CAP_PROP_FPS) or 25
bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=True)
writer, zone_mask, poly = None, None, None
in_zone_run, alarm_on, events, snaps, n = 0, False, [], [], 0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    n += 1
    h, w = frame.shape[:2]
    if zone_mask is None:
        poly = np.int32([(x * w, y * h) for x, y in ZONE])
        zone_mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(zone_mask, [poly], 255)
    fg = bg.apply(frame)
    fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)[1]          # drop shadows (127)
    fg = cv2.morphologyEx(cv2.medianBlur(fg, 5), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.dilate(fg, np.ones((5, 5), np.uint8), iterations=2)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = frame.copy()
    cv2.polylines(out, [poly], True, (0, 255, 255), 2)
    intruders = 0
    for c in contours:
        area = cv2.contourArea(c)
        if area < MIN_AREA or n < 10:            # first frames: background model still learning
            continue
        cmask = np.zeros((h, w), np.uint8)
        cv2.drawContours(cmask, [c], -1, 255, -1)
        inside = cv2.countNonZero(cv2.bitwise_and(cmask, zone_mask)) >= 0.2 * cv2.countNonZero(cmask)
        intruders += inside
        cv2.drawContours(out, [c], -1, (0, 0, 255) if inside else (0, 255, 0), 2)
    in_zone_run = in_zone_run + 1 if intruders else 0
    alarm = in_zone_run >= PERSIST
    if alarm and not alarm_on:
        events.append((n, n / fps, intruders))
        print(f'ALARM at frame {n} (t = {n / fps:.1f} s): {intruders} object(s) in the security zone')
    alarm_on = alarm
    if alarm:
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)
        cv2.putText(out, 'ALARM: object in security zone', (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    if HEADLESS:
        if writer is None:
            writer = cv2.VideoWriter('L06-T08_output.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        writer.write(out)
        if alarm and len(snaps) < 2 and (not snaps or n - snaps[-1][0] > 20):
            snaps.append((n, out, fg))
        if n >= MAX_FRAMES:
            break
    else:
        cv2.imshow('Security monitor (q = quit)', out)
        if alarm and len(snaps) < 2:
            snaps.append((n, out, fg))
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
cap.release()
if writer is not None:
    writer.release()
if not HEADLESS:
    cv2.destroyAllWindows()
if n == 0:
    print('Error: no frames read')
    sys.exit(1)
if not snaps:
    snaps.append((n, out, fg))
snaps.append((n, out, fg))
print(f'Frames processed: {n}; alarm events: {len(events)}')

fig, axes = plt.subplots(2, len(snaps), figsize=(6.5 * len(snaps), 9), squeeze=False)
for i, (k, im, m) in enumerate(snaps):
    axes[0, i].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); axes[0, i].set_title(f'Frame {k}')
    axes[1, i].imshow(m, cmap='gray'); axes[1, i].set_title('Foreground mask (MOG2)')
for ax in axes.flat:
    ax.axis('off')
plt.tight_layout()
plt.savefig('L06-T08_result.png', dpi=110, bbox_inches='tight')
plt.show()
