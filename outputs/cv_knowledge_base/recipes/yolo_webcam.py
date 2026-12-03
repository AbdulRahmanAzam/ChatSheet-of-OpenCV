"""Real-time YOLO object detection from a webcam (ultralytics YOLOv8)

Asks: yolov8 webcam detection; real time object detection from webcam with yolo; run yolo on camera frames
Run: python yolo_webcam.py [source]   (0 = webcam, or a video file; q quits)   pip install ultralytics

How it works: every frame from cv2.VideoCapture goes through model(frame, stream=True); each box gives
xyxy corners, confidence and class id (model.names). yolov8n is the nano model (fast on a CPU);
use yolov8s/m for more accuracy. With CVASSIST_HEADLESS=1 it processes 100 frames without a window.
"""
import os
import sys
import time
import cv2

try:
    from ultralytics import YOLO
except ImportError:
    print('pip install ultralytics')
    sys.exit(2)

HEADLESS = os.environ.get('CVASSIST_HEADLESS') == '1'
source = sys.argv[1] if len(sys.argv) > 1 else '0'
cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
if not cap.isOpened():
    print(f'Error: could not open {source}')
    sys.exit(1)
cap.set(3, 640)
cap.set(4, 480)
model = YOLO('yolov8n.pt')
n, t0, frame = 0, time.time(), None
while True:
    ok, img = cap.read()
    if not ok:
        break
    for r in model(img, stream=True, verbose=False):
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = f'{model.names[int(box.cls[0])]} {float(box.conf[0]):.2f}'
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 2)
            cv2.putText(img, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    n += 1
    cv2.putText(img, f'FPS {n / (time.time() - t0):.1f}', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    frame = img
    if HEADLESS:
        if n >= 100:
            break
        continue
    cv2.imshow('YOLO webcam', img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
if not HEADLESS:
    cv2.destroyAllWindows()
print(f'{n} frames, {n / max(time.time() - t0, 1e-6):.1f} FPS')
if frame is not None:
    cv2.imwrite('yolo_webcam_last.jpg', frame)
