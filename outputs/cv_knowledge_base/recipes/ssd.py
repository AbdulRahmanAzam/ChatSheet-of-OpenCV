"""SSD object detection on an image (pre-trained, torchvision)

Asks: ssd object detection; single shot multibox detector code; ssd mobilenet detect objects; ssd300 vgg16
Run: python ssd.py <image>             (pip install torch torchvision opencv-python)

How it works:
- SSD is a one-stage detector: default (anchor) boxes of several sizes and aspect ratios sit on 6 feature
  maps of different resolution; for each box the network predicts class scores and box offsets in one pass.
- ssd300_vgg16 (VGG16, 300x300 input) is the original SSD; ssdlite320_mobilenet_v3_large is the light
  mobile version (set LITE = True). Both are trained on COCO (91 category ids, names in weights.meta).
- The Lab 09 manual's TensorFlow version loads a saved_model:
  tf.saved_model.load('ssd_mobilenet_v2_fpnlite_320x320/saved_model'), then detector(tf.convert_to_tensor([rgb])).
"""
import sys
import cv2

try:
    import torch
    from torchvision.models import detection as D
except ImportError:
    print('pip install torch torchvision')
    sys.exit(2)

LITE = False        # True: ssdlite320_mobilenet_v3_large (faster, smaller)
CONF = 0.5

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)

weights = D.SSDLite320_MobileNet_V3_Large_Weights.DEFAULT if LITE else D.SSD300_VGG16_Weights.DEFAULT
model = (D.ssdlite320_mobilenet_v3_large if LITE else D.ssd300_vgg16)(weights=weights).eval()
names = weights.meta['categories']
x = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
with torch.no_grad():
    out = model([x])[0]                     # boxes (x1, y1, x2, y2), labels, scores
n = 0
for box, label, score in zip(out['boxes'], out['labels'], out['scores']):
    if score < CONF:
        continue
    n += 1
    x1, y1, x2, y2 = map(int, box.tolist())
    print(f'{names[int(label)]:12s} {float(score):.2f}  box ({x1}, {y1}, {x2}, {y2})')
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
    cv2.putText(img, f'{names[int(label)]} {float(score):.2f}', (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
print(f'{n} objects')
cv2.imwrite('ssd_result.jpg', img)
