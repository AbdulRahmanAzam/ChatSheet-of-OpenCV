"""RetinaNet object detection on an image (pre-trained, torchvision)

Asks: retinanet object detection; load pretrained retinanet pytorch; retinanet resnet50 fpn code
Run: python retinanet.py <image>       (pip install torch torchvision opencv-python)

How it works:
- RetinaNet = ResNet-50 backbone + Feature Pyramid Network + two small heads (class, box) on every pyramid
  level; one-stage, anchors on every FPN level.
- Focal loss FL(p) = -(1 - p)^gamma log(p) down-weights the many easy background anchors during training,
  which is why a one-stage detector reaches two-stage accuracy (good on small objects, slower than YOLO).
- weights="DEFAULT" replaces the manual's pretrained=True in current torchvision (COCO weights download once).
"""
import sys
import cv2

try:
    import torch
    from torchvision.models.detection import retinanet_resnet50_fpn, RetinaNet_ResNet50_FPN_Weights
except ImportError:
    print('pip install torch torchvision')
    sys.exit(2)

CONF = 0.5

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)

weights = RetinaNet_ResNet50_FPN_Weights.DEFAULT
model = retinanet_resnet50_fpn(weights=weights).eval()
print('RetinaNet model loaded successfully!')
names = weights.meta['categories']
x = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
with torch.no_grad():
    out = model([x])[0]
n = 0
for box, label, score in zip(out['boxes'], out['labels'], out['scores']):
    if score < CONF:
        continue
    n += 1
    x1, y1, x2, y2 = map(int, box.tolist())
    print(f'{names[int(label)]:12s} {float(score):.2f}  box ({x1}, {y1}, {x2}, {y2})')
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 140, 255), 2)
    cv2.putText(img, f'{names[int(label)]} {float(score):.2f}', (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)
print(f'{n} objects')
cv2.imwrite('retinanet_result.jpg', img)
