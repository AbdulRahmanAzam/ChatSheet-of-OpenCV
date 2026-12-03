"""Lab 02 Task 3: Real-Time Echocardiogram Video Analysis

Run: python L02_T03.py <ultrasound.mp4>     (press q to quit the live window)

Approach:
1. cv2.VideoCapture(path) reads the .mp4 file (not a webcam); check isOpened().
2. while loop over frames; for every frame (converted to grayscale):
   a. histogram equalization (fights the murky low contrast),
   b. COLORMAP_JET heat map (highlights intensity / flow regions),
   c. colour balance (gray-world gains so no channel dominates),
   d. log transform (reveals the dark heart chambers),
   e. power law with gamma > 1 (GAMMA = 1.5) to suppress the bright backscatter noise.
3. np.hstack the raw frame and the enhanced frames into one monitoring strip, shown with cv2.imshow.
   With CVASSIST_HEADLESS=1 (or on a computer without a display) nothing is shown: the strip is written
   to L02-T03_output.mp4 and one strip is saved as L02-T03_result.png.

Answers:
- Gamma > 1 darkens midtones and highlights, so isolated bright speckle (backscatter) drops while the
  bright cardiac walls stay visible; gamma < 1 would amplify the noise instead.
- Each step is a per-pixel lookup or a 256-bin histogram, so the pipeline runs in real time.
"""
import os
import sys
import cv2
import numpy as np

GAMMA = 1.5                    # > 1 suppresses bright backscatter
WIDTH = 320                    # each panel is resized to this width for the monitoring strip
MAX_FRAMES = 150               # headless runs stop after this many frames
HEADLESS = os.environ.get('CVASSIST_HEADLESS') == '1'

LOG_LUT = np.uint8(np.clip(255 / np.log(256) * np.log1p(np.arange(256)), 0, 255))
GAMMA_LUT = np.uint8(np.clip(255 * (np.arange(256) / 255) ** GAMMA, 0, 255))


def gray_world(bgr):
    f = bgr.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)
    return np.clip(f * (means.mean() / np.maximum(means, 1e-6)), 0, 255).astype(np.uint8)


def label(img, text):
    out = img.copy()
    cv2.putText(out, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def enhance(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    eq = cv2.equalizeHist(gray)
    heat = cv2.applyColorMap(eq, cv2.COLORMAP_JET)
    balanced = gray_world(heat)
    log_img = cv2.LUT(gray, LOG_LUT)
    gamma_img = cv2.LUT(eq, GAMMA_LUT)
    as_bgr = lambda g: cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    panels = [(frame, 'raw'), (as_bgr(eq), 'equalized'), (balanced, 'JET + balance'),
              (as_bgr(log_img), 'log'), (as_bgr(gamma_img), f'gamma {GAMMA}')]
    h = int(frame.shape[0] * WIDTH / frame.shape[1])
    return np.hstack([label(cv2.resize(p, (WIDTH, h)), t) for p, t in panels])


source = sys.argv[1] if len(sys.argv) > 1 else 'data/echo.mp4'
cap = cv2.VideoCapture(source)
if not cap.isOpened():
    print(f'Error: could not open video {source}')
    sys.exit(1)
fps = cap.get(cv2.CAP_PROP_FPS) or 25

writer, n, snapshot = None, 0, None
while True:
    ok, frame = cap.read()
    if not ok:
        break
    strip = enhance(frame)
    n += 1
    if n == 1:
        snapshot = strip
    if HEADLESS:
        if writer is None:
            writer = cv2.VideoWriter('L02-T03_output.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps, strip.shape[1::-1])
        writer.write(strip)
        if n == 30:
            snapshot = strip           # a frame after the start, when the heart is moving
        if n >= MAX_FRAMES:
            break
    else:
        cv2.imshow('Echo: raw | equalized | JET + balance | log | gamma', strip)
        if cv2.waitKey(int(1000 / fps)) & 0xFF == ord('q'):
            break

cap.release()
if writer is not None:
    writer.release()
if not HEADLESS:
    cv2.destroyAllWindows()
if snapshot is not None:
    cv2.imwrite('L02-T03_result.png', snapshot)
print(f'Processed {n} frames at {fps:.0f} fps; strip size {snapshot.shape[1]}x{snapshot.shape[0]}' if snapshot is not None
      else 'No frames read')
