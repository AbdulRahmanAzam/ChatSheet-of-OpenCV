"""Faster R-CNN object detection on an image (pre-trained COCO model, torchvision)

Asks: faster rcnn pretrained detect objects; faster r-cnn inference pytorch; two stage detector code
Run: python faster_rcnn.py <image>     (pip install torch torchvision opencv-python)

How it works (two-stage R-CNN family):
1. Backbone CNN (ResNet-50 + FPN) computes features of the whole image once.
2. Region Proposal Network: anchors on the feature map -> objectness + box refinement -> ~1000 proposals.
3. RoI Align crops a 7x7 feature for every proposal; the head classifies it and refines its box.
(R-CNN ran a CNN on ~2000 selective-search crops; Fast R-CNN shared the features; Faster R-CNN replaced
selective search with the RPN.) Training on your own data: see `cvassist lab L08-T01`.
"""
import sys
import cv2

try:
    import torch
    from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
except ImportError:
    print('pip install torch torchvision')
    sys.exit(2)

CONF = 0.6

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)

weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
model = fasterrcnn_resnet50_fpn(weights=weights).eval()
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
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.putText(img, f'{names[int(label)]} {float(score):.2f}', (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
print(f'{n} objects')
cv2.imwrite('faster_rcnn_result.jpg', img)
