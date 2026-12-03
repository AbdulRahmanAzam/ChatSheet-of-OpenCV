"""Lab 09 Task 2: YOLOv3, SSD and RetinaNet on the Same Images / Video / Webcam

Run: python L09_T02.py <image(s), video file or 0 for webcam> [--fast]
     pip install ultralytics torch torchvision opencv-python matplotlib

Approach (all three pre-trained on COCO, so the same 80 classes can be compared):
1. YOLOv3 - ultralytics 'yolov3u.pt' (YOLOv3 with the ultralytics head; with --fast 'yolov3-tinyu.pt').
   (OpenCV DNN alternative: cv2.dnn.readNetFromDarknet('yolov3.cfg', 'yolov3.weights').)
2. SSD - torchvision ssd300_vgg16 (VGG16 backbone, 300x300 input, default boxes on 6 feature maps);
   with --fast ssdlite320_mobilenet_v3_large.
3. RetinaNet - torchvision retinanet_resnet50_fpn (ResNet-50 + FPN, focal loss) - weights="DEFAULT"
   replaces the manual's pretrained=True in current torchvision.
4. Every model gets the same frame; detections above CONF are drawn with class label and confidence
   (one colour per model) and listed on stdout. Images: one row per image, one column per model.
   Video/webcam: the three results side by side per frame (q quits; headless writes
   L09-T02_output.mp4, at most MAX_FRAMES frames).

Observations:
- All three find the large, common objects; they differ on small and crowded objects and in confidence
  (RetinaNet usually highest, SSD300 misses small objects because of its low input resolution).
"""
import os
import sys
import time
import cv2
import numpy as np

try:
    import torch
    import torchvision
    from torchvision.models import detection as tvd
    from ultralytics import YOLO
except ImportError:
    print('This task needs PyTorch, torchvision and ultralytics: pip install torch torchvision ultralytics')
    sys.exit(2)

CONF = 0.5
MAX_FRAMES = 60
HEADLESS = os.environ.get('CVASSIST_HEADLESS') == '1'
FAST = '--fast' in sys.argv
IMAGE_EXT = ('.jpg', '.jpeg', '.png', '.bmp')
COLOURS = {'YOLOv3': (255, 0, 255), 'SSD': (0, 200, 0), 'RetinaNet': (0, 140, 255)}


class TorchvisionDetector:
    def __init__(self, builder, weights):
        self.weights = weights
        self.model = builder(weights=weights).eval()
        self.names = weights.meta['categories']

    @torch.no_grad()
    def __call__(self, bgr):
        x = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
        out = self.model([x])[0]
        return [(b.tolist(), float(s), self.names[int(l)]) for b, s, l in zip(out['boxes'], out['scores'], out['labels'])
                if float(s) >= CONF]


class YoloDetector:
    def __init__(self, weights):
        self.model = YOLO(weights)

    def __call__(self, bgr):
        r = self.model(bgr, verbose=False, conf=CONF)[0]
        return [(b.xyxy[0].tolist(), float(b.conf[0]), self.model.names[int(b.cls[0])]) for b in r.boxes]


def load_models():
    if FAST:
        ssd = TorchvisionDetector(tvd.ssdlite320_mobilenet_v3_large, tvd.SSDLite320_MobileNet_V3_Large_Weights.DEFAULT)
    else:
        ssd = TorchvisionDetector(tvd.ssd300_vgg16, tvd.SSD300_VGG16_Weights.DEFAULT)
    return {'YOLOv3': YoloDetector('yolov3-tinyu.pt' if FAST else 'yolov3u.pt'),
            'SSD': ssd,
            'RetinaNet': TorchvisionDetector(tvd.retinanet_resnet50_fpn, tvd.RetinaNet_ResNet50_FPN_Weights.DEFAULT)}


def draw(frame, dets, name):
    out = frame.copy()
    for (x1, y1, x2, y2), s, label in dets:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, COLOURS[name], 2)
        cv2.putText(out, f'{label} {s:.2f}', (p1[0], max(15, p1[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOURS[name], 2)
    cv2.putText(out, name, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOURS[name], 2)
    return out


args = [a for a in sys.argv[1:] if a != '--fast'] or ['0']
torch.set_grad_enabled(False)
models = load_models()
print('Models:', {k: (m.weights.name if hasattr(m, 'weights') else 'ultralytics') for k, m in models.items()})

if all(a.lower().endswith(IMAGE_EXT) for a in args):
    import matplotlib.pyplot as plt
    rows = []
    for p in args:
        img = cv2.imread(p)
        if img is None:
            print(f'Error: could not load {p}')
            sys.exit(1)
        row = []
        print(f'\n{os.path.basename(p)}')
        for name, m in models.items():
            t = time.time()
            dets = m(img)
            dt = time.time() - t
            print(f'  {name:<10} {len(dets):2d} objects in {1000 * dt:6.0f} ms: ' +
                  ', '.join(f'{lab} {s:.2f}' for _, s, lab in sorted(dets, key=lambda d: -d[1])))
            row.append(draw(img, dets, name))
        rows.append(row)
    fig, axes = plt.subplots(len(rows), 3, figsize=(21, 5.5 * len(rows)), squeeze=False)
    for r, row in enumerate(rows):
        for c, (im, name) in enumerate(zip(row, models)):
            axes[r, c].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); axes[r, c].set_title(name); axes[r, c].axis('off')
    plt.tight_layout()
    plt.savefig('L09-T02_result.png', dpi=100, bbox_inches='tight')
    plt.show()
else:
    src = args[0]
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if not cap.isOpened():
        print(f'Error: could not open video source {src}')
        sys.exit(1)
    writer, n, strip = None, 0, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        panels = [draw(frame, m(frame), name) for name, m in models.items()]
        strip = np.hstack(panels)
        n += 1
        if HEADLESS:
            if writer is None:
                writer = cv2.VideoWriter('L09-T02_output.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 10, strip.shape[1::-1])
            writer.write(strip)
            if n >= MAX_FRAMES:
                break
        else:
            cv2.imshow('YOLOv3 | SSD | RetinaNet (q = quit)', strip)
            if cv2.waitKey(1) == ord('q'):
                break
    cap.release()
    if writer is not None:
        writer.release()
    if not HEADLESS:
        cv2.destroyAllWindows()
    if strip is None:
        print('Error: no frames read')
        sys.exit(1)
    cv2.imwrite('L09-T02_result.png', strip)
    print(f'Frames processed: {n}')
