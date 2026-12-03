"""Lab 09 Task 3: Measure and Record Speed, Confidence and Size of YOLOv3, SSD and RetinaNet

Run: python L09_T03.py <image(s) or a video file> [--fast]
     pip install ultralytics torch torchvision opencv-python matplotlib pandas

Approach:
1. Load the three COCO-pretrained detectors of Task 2 (YOLOv3 = ultralytics yolov3u.pt, SSD =
   torchvision ssd300_vgg16, RetinaNet = torchvision retinanet_resnet50_fpn; --fast uses the small
   variants yolov3-tinyu / ssdlite320_mobilenet_v3_large for slow laptops).
2. Model size: number of parameters and size of the weights in MB (float32 = 4 bytes per parameter).
3. Speed: one warm-up run per model (excluded - it includes memory allocation), then every test frame
   is timed with time.perf_counter(); inference time per frame = mean, FPS = 1 / mean.
   Video input: the first N_FRAMES frames are used.
4. Accuracy / confidence: detections with score >= CONF, mean confidence per object type (class) and
   per model. (True accuracy - mAP - needs ground-truth boxes; with no labels, the confidence on the
   same objects and the number of objects found are the comparable measures.)
5. Results: printed tables, saved as L09-T03_metrics.csv (used by Task 4) and a bar chart figure.

Observations:
- On a CPU, inference time grows with input resolution and backbone size: SSD-lite/YOLO-tiny are
  fastest, RetinaNet (ResNet-50 + FPN at ~800 px) the slowest. Read the actual numbers from the table;
  they depend on the computer.
"""
import os
import sys
import time
from collections import defaultdict
import cv2
import numpy as np
import matplotlib.pyplot as plt

try:
    import pandas as pd
    import torch
    from torchvision.models import detection as tvd
    from ultralytics import YOLO
except ImportError:
    print('This task needs pandas, PyTorch, torchvision and ultralytics: pip install pandas torch torchvision ultralytics')
    sys.exit(2)

CONF = 0.5
N_FRAMES = 20
FAST = '--fast' in sys.argv
IMAGE_EXT = ('.jpg', '.jpeg', '.png', '.bmp')


class TV:
    def __init__(self, builder, weights):
        self.model = builder(weights=weights).eval()
        self.names = weights.meta['categories']
        self.params = sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def __call__(self, bgr):
        x = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
        o = self.model([x])[0]
        return [(self.names[int(l)], float(s)) for s, l in zip(o['scores'], o['labels']) if float(s) >= CONF]


class Yolo:
    def __init__(self, w):
        self.model = YOLO(w)
        self.params = sum(p.numel() for p in self.model.model.parameters())

    def __call__(self, bgr):
        r = self.model(bgr, verbose=False, conf=CONF)[0]
        return [(self.model.names[int(c)], float(s)) for c, s in zip(r.boxes.cls, r.boxes.conf)]


def frames_from(args):
    if all(a.lower().endswith(IMAGE_EXT) for a in args):
        out = [cv2.imread(a) for a in args]
        if any(f is None for f in out):
            print('Error: could not load one of the images')
            sys.exit(1)
        return out
    cap = cv2.VideoCapture(args[0])
    if not cap.isOpened():
        print(f'Error: could not open {args[0]}')
        sys.exit(1)
    out = []
    while len(out) < N_FRAMES:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    return out


args = [a for a in sys.argv[1:] if a != '--fast']
if not args:
    print('Give test images or a video file')
    sys.exit(1)
frames = frames_from(args)
torch.set_num_threads(max(1, os.cpu_count() or 1))
models = {'YOLOv3' + ('-tiny' if FAST else ''): Yolo('yolov3-tinyu.pt' if FAST else 'yolov3u.pt'),
          'SSDlite320' if FAST else 'SSD300': (TV(tvd.ssdlite320_mobilenet_v3_large, tvd.SSDLite320_MobileNet_V3_Large_Weights.DEFAULT)
                                              if FAST else TV(tvd.ssd300_vgg16, tvd.SSD300_VGG16_Weights.DEFAULT)),
          'RetinaNet': TV(tvd.retinanet_resnet50_fpn, tvd.RetinaNet_ResNet50_FPN_Weights.DEFAULT)}

rows, per_class = [], defaultdict(dict)
for name, m in models.items():
    m(frames[0])                                   # warm-up
    times, confs, by_cls = [], [], defaultdict(list)
    for f in frames:
        t = time.perf_counter()
        dets = m(f)
        times.append(time.perf_counter() - t)
        for c, s in dets:
            confs.append(s)
            by_cls[c].append(s)
    ms = 1000 * np.mean(times)
    rows.append({'model': name, 'params_M': m.params / 1e6, 'size_MB': m.params * 4 / 2 ** 20,
                 'ms_per_frame': ms, 'FPS': 1000 / ms, 'objects_per_frame': len(confs) / len(frames),
                 'mean_conf': float(np.mean(confs)) if confs else 0.0})
    for c, v in by_cls.items():
        per_class[c][name] = float(np.mean(v))

df = pd.DataFrame(rows)
pd.set_option('display.width', 140)
print(f'{len(frames)} test frames, CPU threads {torch.get_num_threads()}, CUDA {torch.cuda.is_available()}')
print(df.round(3).to_string(index=False))
pc = pd.DataFrame(per_class).T.sort_index()
print('\nMean confidence per object type (blank = not detected):')
print(pc.round(2).to_string(na_rep=''))
df.to_csv('L09-T03_metrics.csv', index=False)
pc.to_csv('L09-T03_per_class.csv')
print('\nSaved L09-T03_metrics.csv and L09-T03_per_class.csv')

fig, axes = plt.subplots(1, 4, figsize=(22, 4.8))
for ax, col, t in zip(axes[:3], ['FPS', 'ms_per_frame', 'size_MB'], ['Detection speed (FPS)', 'Inference time per frame (ms)',
                                                                   'Model size (MB, float32)']):
    ax.bar(df['model'], df[col], color=['#a050c0', '#40a040', '#e08020'])
    ax.set_title(t)
    for i, v in enumerate(df[col]):
        ax.text(i, v, f'{v:.1f}', ha='center', va='bottom')
top = pc.loc[pc.notna().sum(axis=1).sort_values(ascending=False).index[:8]] if len(pc) else pc
if len(top):
    top.plot.bar(ax=axes[3], color=['#a050c0', '#40a040', '#e08020'])
axes[3].set_title('Mean confidence per object type'); axes[3].set_ylim(0, 1)
plt.tight_layout()
plt.savefig('L09-T03_result.png', dpi=100, bbox_inches='tight')
plt.show()
