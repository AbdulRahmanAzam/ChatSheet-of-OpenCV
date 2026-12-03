"""Lab 09 Task 1: YOLO on a Live Web Camera to Detect Lab Assets

Run: python L09_T01.py [source]     (0 = webcam (default), or a video file, or a single image)
     pip install ultralytics opencv-python

Approach (Lab 09 manual, ultralytics YOLOv8):
1. model = YOLO('yolov8n.pt') - the nano model, pre-trained on COCO (80 classes); the weights download
   automatically on the first run (6 MB).
2. cv2.VideoCapture(0) at 640x480; every frame goes through model(frame, stream=True).
3. For every box: xyxy corners, confidence (rounded up to 2 decimals as in the manual), class name.
   Lab assets are the COCO classes found in a computer lab (LAB_ASSETS): tv (monitor), laptop, mouse,
   keyboard, cell phone, chair, book, ... - they are drawn in magenta with "name conf"; other classes
   (person, ...) are drawn thin in grey.
4. Per frame: count of each asset type and FPS on screen; the totals (max seen at once) are printed at
   the end - a simple asset inventory. q quits.
Headless (CVASSIST_HEADLESS=1) or video/image source: at most MAX_FRAMES frames, output written to
L09-T01_output.mp4 / L09-T01_result.png.

Observations:
- COCO has no class "CPU" or "projector": those would need a custom-trained model (label your own
  images, then model.train(data='lab.yaml')). Small or partly hidden assets get low confidence;
  CONF filters them.
"""
import math
import os
import sys
import time
from collections import Counter
import cv2

try:
    from ultralytics import YOLO
except ImportError:
    print('This task needs ultralytics: pip install ultralytics')
    sys.exit(2)

WEIGHTS = 'yolov8n.pt'        # any YOLO version: yolov5nu.pt, yolov8s.pt, yolo11n.pt ...
CONF = 0.35                   # minimum confidence to show a detection
LAB_ASSETS = {'tv', 'laptop', 'mouse', 'keyboard', 'cell phone', 'chair', 'book', 'clock', 'remote',
              'backpack', 'bottle', 'cup', 'dining table', 'potted plant', 'scissors'}
MAX_FRAMES = 150
HEADLESS = os.environ.get('CVASSIST_HEADLESS') == '1'
IMAGE_EXT = ('.jpg', '.jpeg', '.png', '.bmp')


def detect(model, frame):
    counts = Counter()
    for r in model(frame, stream=True, verbose=False):
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = math.ceil(float(box.conf[0]) * 100) / 100
            name = model.names[int(box.cls[0])]
            if conf < CONF:
                continue
            if name in LAB_ASSETS:
                counts[name] += 1
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 3)
                cv2.putText(frame, f'{name} {conf:.2f}', (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (160, 160, 160), 1)
                cv2.putText(frame, name, (x1, max(15, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1)
    return counts


source = sys.argv[1] if len(sys.argv) > 1 else '0'
model = YOLO(WEIGHTS)
inventory, frames, t0 = Counter(), 0, time.time()

if source.lower().endswith(IMAGE_EXT):
    img = cv2.imread(source)
    if img is None:
        print(f'Error: could not load {source}')
        sys.exit(1)
    t = time.time()
    counts = detect(model, img)
    dt = time.time() - t
    inventory, frames = counts, 1
    cv2.putText(img, f'assets: {sum(counts.values())}  ({1000 * dt:.0f} ms)', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    last = img
else:
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        print(f'Error: could not open video source {source}')
        sys.exit(1)
    cap.set(3, 640)
    cap.set(4, 480)
    file_mode = HEADLESS or not source.isdigit()
    writer, last = None, None
    while True:
        ok, img = cap.read()
        if not ok:
            break
        counts = detect(model, img)
        frames += 1
        for k, v in counts.items():
            inventory[k] = max(inventory[k], v)
        fps = frames / (time.time() - t0)
        cv2.putText(img, f'FPS {fps:.1f}  ' + ', '.join(f'{k}:{v}' for k, v in counts.items()), (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        last = img
        if file_mode:
            if writer is None:
                writer = cv2.VideoWriter('L09-T01_output.mp4', cv2.VideoWriter_fourcc(*'mp4v'),
                                         cap.get(cv2.CAP_PROP_FPS) or 25, img.shape[1::-1])
            writer.write(img)
            if HEADLESS and frames >= MAX_FRAMES:
                break
        if not HEADLESS:
            cv2.imshow('Webcam - lab assets (q = quit)', img)
            if cv2.waitKey(1) == ord('q'):
                break
    cap.release()
    if writer is not None:
        writer.release()
    if not HEADLESS:
        cv2.destroyAllWindows()
    if last is None:
        print('Error: no frames read')
        sys.exit(1)

elapsed = time.time() - t0
print(f'Frames: {frames}, average {frames / elapsed:.1f} FPS (model {WEIGHTS}, CPU/GPU as available)')
print(f'{"lab asset":<15}{"count (max in one frame)":>26}')
for k, v in sorted(inventory.items()):
    print(f'{k:<15}{v:>26}')
if not inventory:
    print('No lab assets detected (lower CONF or point the camera at monitors / keyboards / mice)')
cv2.imwrite('L09-T01_result.png', last)
