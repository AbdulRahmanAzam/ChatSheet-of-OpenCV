"""YOLOv3 object detection on an image (boxes, class labels, confidence)

Asks: detect objects with yolov3; yolo v3 object detection code; run yolov3 on an image; yolov3 opencv dnn cfg weights
Run: python yolov3.py <image>          (pip install ultralytics opencv-python)

How it works:
- YOLOv3 is a one-stage detector: one pass of the Darknet-53 network predicts boxes, objectness and class
  scores at 3 scales (grids of stride 32, 16, 8) - small objects are found on the finest grid.
- ultralytics 'yolov3u.pt' (COCO, 80 classes) downloads by itself; 'yolov3-tinyu.pt' is the fast version.
- Classic OpenCV DNN version (needs yolov3.cfg + yolov3.weights from the Darknet site):
      net = cv2.dnn.readNetFromDarknet('yolov3.cfg', 'yolov3.weights')
      blob = cv2.dnn.blobFromImage(img, 1/255, (416, 416), swapRB=True, crop=False)
      net.setInput(blob); outs = net.forward(net.getUnconnectedOutLayersNames())
      # each row: cx, cy, w, h, objectness, 80 class scores -> keep score > 0.5, then cv2.dnn.NMSBoxes
"""
import sys
import cv2

try:
    from ultralytics import YOLO
except ImportError:
    print('pip install ultralytics')
    sys.exit(2)

CONF = 0.5          # minimum confidence

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)

model = YOLO('yolov3u.pt')
result = model(img, conf=CONF, verbose=False)[0]
for box in result.boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    name, conf = model.names[int(box.cls[0])], float(box.conf[0])
    print(f'{name:12s} {conf:.2f}  box ({x1}, {y1}, {x2}, {y2})')
    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 2)
    cv2.putText(img, f'{name} {conf:.2f}', (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
print(f'{len(result.boxes)} objects')
cv2.imwrite('yolov3_result.jpg', img)
