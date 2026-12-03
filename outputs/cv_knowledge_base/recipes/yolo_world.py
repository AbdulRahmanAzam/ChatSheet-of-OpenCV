"""Zero-shot (open-vocabulary) object detection with YOLO-World: detect classes named by text

Asks: zero shot object detection; yolo world custom class names; detect objects by text prompt
Run: python yolo_world.py <image> [class names ...]      pip install ultralytics

How it works: YOLO-World matches region features with text embeddings (CLIP) of the class names you set,
so it finds classes it was never trained on as boxes. Plain YOLOv8 cannot do this: its 80 COCO classes are
fixed (the manual's names= argument does not exist in predict). First run installs CLIP
(pip install git+https://github.com/ultralytics/CLIP.git) and downloads yolov8s-world.pt (~25 MB).
"""
import sys
import cv2

try:
    from ultralytics import YOLO
except ImportError:
    print('pip install ultralytics')
    sys.exit(2)

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
classes = sys.argv[2:] or ['person', 'ball', 'shoe']
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)

model = YOLO('yolov8s-world.pt')
model.set_classes(classes)
r = model.predict(img, conf=0.2, verbose=False)[0]
for box in r.boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    label = f'{classes[int(box.cls[0])]} {float(box.conf[0]):.2f}'
    print(label, (x1, y1, x2, y2))
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 2)
    cv2.putText(img, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
print(f'{len(r.boxes)} objects for prompts {classes}')
cv2.imwrite('yolo_world_result.jpg', img)
