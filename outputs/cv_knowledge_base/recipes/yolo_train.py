"""Train (fine-tune) YOLOv8 on your own labelled dataset

Asks: train yolov8 on custom dataset; fine tune ultralytics yolo on my images; custom object detection training
Run: python yolo_train.py <data.yaml> [epochs]     pip install ultralytics

Dataset layout (YOLO format):
    dataset/images/train/*.jpg   dataset/labels/train/*.txt   (same names)
    dataset/images/val/*.jpg     dataset/labels/val/*.txt
    each label line: class_id cx cy w h   (all divided by image width/height, 0..1)
data.yaml:
    path: dataset
    train: images/train
    val: images/val
    names: {0: monitor, 1: keyboard, 2: mouse}
Label images with LabelImg / CVAT / Roboflow (export "YOLO"). Without arguments the script trains 1 epoch on
the tiny built-in 'coco8.yaml' example (downloads 1 MB) to show the whole loop.
Transfer learning: start from yolov8n.pt (COCO weights), so a few hundred images are enough.
"""
import sys

try:
    from ultralytics import YOLO
except ImportError:
    print('pip install ultralytics')
    sys.exit(2)

data = sys.argv[1] if len(sys.argv) > 1 else 'coco8.yaml'
epochs = int(sys.argv[2]) if len(sys.argv) > 2 else (1 if data == 'coco8.yaml' else 50)

model = YOLO('yolov8n.pt')                                  # pre-trained start point
model.train(data=data, epochs=epochs, imgsz=640, batch=8, device='cpu' if not __import__('torch').cuda.is_available() else 0)
metrics = model.val()                                       # mAP on the validation images
print(f'mAP50 = {metrics.box.map50:.3f}, mAP50-95 = {metrics.box.map:.3f}')
print('Best weights: runs/detect/train*/weights/best.pt  ->  YOLO("best.pt")("new_image.jpg")')
