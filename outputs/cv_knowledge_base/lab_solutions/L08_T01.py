"""Lab 08 Task: Object Detection Using Region-based CNNs (Faster R-CNN) on a Dataset of Your Choice

Run: python L08_T01.py                          (built-in "shapes" dataset, generated on the fly)
     python L08_T01.py <annotations.csv> <images folder> [epochs]
     CSV: one row per box, columns image_names, xmin, ymin, xmax, ymax and one class column (any name,
     e.g. cell_type as in the manual's BCCD train.csv, or label) - the same format the manual uses.
     pip install torch torchvision matplotlib pandas

Approach:
1. Dataset (not BCCD): by default a synthetic "shapes" dataset - circles, squares and triangles of
   random size, colour and position on textured backgrounds, with exact boxes - so the whole pipeline
   runs offline in a few minutes on a CPU. With your own CSV (e.g. Penn-Fudan pedestrians, a Kaggle
   dataset, or your own lab photos labelled with LabelImg) the same code trains on it. 80% train,
   20% test, split by image.
2. Model: torchvision Faster R-CNN (fasterrcnn_mobilenet_v3_large_320_fpn, pre-trained on COCO) - the
   R-CNN family in one network:
   - region proposal: the Region Proposal Network slides over the feature map and proposes boxes
     (R-CNN used selective search, ~2000 regions per image, outside the network);
   - feature extraction: one CNN pass (MobileNetV3 + FPN) for the whole image; RoI Align cuts a
     fixed-size feature for every proposal (Fast R-CNN idea - R-CNN ran the CNN on every crop);
   - classification + box regression: the head predicts the class and refines the box.
   The COCO box predictor is replaced by a new FastRCNNPredictor for our classes (+ background):
   transfer learning, so few images and epochs are enough.
3. Training: SGD (lr 0.01, momentum 0.9, weight decay 5e-4), batch 4, EPOCHS epochs, loss = RPN
   objectness + RPN box + classifier + box regression losses (printed per epoch).
4. Evaluation on the test images: average precision at IoU 0.5 per class (VOC all-point AP) and mAP;
   predictions (score >= 0.5) drawn next to the ground truth. Model saved as frcnn_custom.pth.

Observations:
- The loss falls quickly because the backbone is pre-trained; mAP@0.5 on the test images shows how well
  boxes and classes are found. Typical errors: small or overlapping objects, and similar-looking classes.
"""
import os
import random
import sys
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt

try:
    import torch
    import torchvision
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn, FasterRCNN_MobileNet_V3_Large_320_FPN_Weights
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
except ImportError:
    print('This task needs PyTorch and torchvision: pip install torch torchvision')
    sys.exit(2)

EPOCHS = 8               # more epochs = better boxes; 8 is enough for the shapes data
N_SYNTH = 160            # images in the generated dataset
SIZE = 320
BATCH = 4
SCORE = 0.5
SEED = 0


def make_shapes(n):
    """Synthetic detection dataset: list of (image BGR, boxes [[x1,y1,x2,y2]], labels [names])."""
    rng = np.random.default_rng(SEED)
    data = []
    for _ in range(n):
        base = rng.integers(60, 200, 3)
        img = np.clip(base + rng.normal(0, 25, (SIZE, SIZE, 3)), 0, 255).astype(np.uint8)
        img = cv2.GaussianBlur(img, (5, 5), 0)
        boxes, labels = [], []
        for _ in range(rng.integers(1, 5)):
            for _try in range(20):
                s = int(rng.integers(30, 90))
                x, y = int(rng.integers(0, SIZE - s)), int(rng.integers(0, SIZE - s))
                if all(x + s < b[0] or x > b[2] or y + s < b[1] or y > b[3] for b in boxes):
                    break
            else:
                continue
            col = tuple(int(c) for c in rng.integers(0, 256, 3))
            kind = ['circle', 'square', 'triangle'][int(rng.integers(0, 3))]
            if kind == 'circle':
                cv2.circle(img, (x + s // 2, y + s // 2), s // 2, col, -1)
            elif kind == 'square':
                cv2.rectangle(img, (x, y), (x + s, y + s), col, -1)
            else:
                cv2.fillPoly(img, [np.int32([[x + s // 2, y], [x + s, y + s], [x, y + s]])], col)
            boxes.append([x, y, x + s, y + s])
            labels.append(kind)
        data.append((img, boxes, labels))
    return data


def load_csv(csv_path, folder):
    import pandas as pd
    df = pd.read_csv(csv_path)
    coord = {'image_names', 'xmin', 'ymin', 'xmax', 'ymax'}
    missing = coord - set(df.columns)
    if missing:
        print(f'Error: CSV needs the columns {sorted(coord)} plus a class column; missing {sorted(missing)}')
        sys.exit(1)
    cls_col = [c for c in df.columns if c not in coord][0]
    data = []
    for name, g in df.groupby('image_names'):
        img = cv2.imread(os.path.join(folder, str(name)))
        if img is None:
            print(f'Warning: skipping {name} (cannot read)')
            continue
        data.append((img, g[['xmin', 'ymin', 'xmax', 'ymax']].values.astype(float).tolist(), g[cls_col].astype(str).tolist()))
    return data


def to_tensor(img):
    return torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def average_precision(preds, gts, cls):
    """VOC all-point AP at IoU 0.5 for one class. preds: [(img, score, box, label)], gts: per image."""
    p = sorted([x for x in preds if x[3] == cls], key=lambda x: -x[1])
    n_gt = sum(sum(1 for l in g[1] if l == cls) for g in gts)
    if n_gt == 0:
        return float('nan')
    used = [set() for _ in gts]
    tp = []
    for i, s, box, _ in p:
        best, bj = 0, -1
        for j, (gb, gl) in enumerate(zip(*gts[i])):
            if gl == cls and j not in used[i] and iou(box, gb) > best:
                best, bj = iou(box, gb), j
        tp.append(best >= 0.5)
        if best >= 0.5:
            used[i].add(bj)
    tp = np.array(tp, float)
    if not len(tp):
        return 0.0
    rec = np.cumsum(tp) / n_gt
    prec = np.cumsum(tp) / np.arange(1, len(tp) + 1)
    mrec, mpre = np.r_[0, rec, 1], np.r_[0, prec, 0]
    for k in range(len(mpre) - 2, -1, -1):
        mpre[k] = max(mpre[k], mpre[k + 1])
    idx = np.flatnonzero(mrec[1:] != mrec[:-1])
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


random.seed(SEED)
torch.manual_seed(SEED)
if len(sys.argv) >= 3:
    data, dname = load_csv(sys.argv[1], sys.argv[2]), os.path.basename(sys.argv[1])
    if len(sys.argv) > 3:
        EPOCHS = int(sys.argv[3])
else:
    data, dname = make_shapes(N_SYNTH), 'synthetic shapes'
if len(data) < 5:
    print('Error: need at least 5 annotated images')
    sys.exit(1)
classes = sorted({l for _, _, ls in data for l in ls})
cid = {c: i + 1 for i, c in enumerate(classes)}            # 0 = background
random.shuffle(data)
n_test = max(1, len(data) // 5)
test, train = data[:n_test], data[n_test:]
print(f'Dataset: {dname}; classes {classes}; {len(train)} train / {len(test)} test images; '
      f'{sum(len(b) for _, b, _ in train)} training boxes')

model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT)
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, len(classes) + 1)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01, momentum=0.9, weight_decay=5e-4)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, EPOCHS * 2 // 3), gamma=0.1)

losses = []
t0 = time.time()
for ep in range(EPOCHS):
    model.train()
    random.shuffle(train)
    total = 0.0
    for k in range(0, len(train), BATCH):
        batch = train[k:k + BATCH]
        imgs = [to_tensor(im).to(device) for im, _, _ in batch]
        targets = [{'boxes': torch.tensor(b, dtype=torch.float32, device=device).reshape(-1, 4),
                    'labels': torch.tensor([cid[l] for l in ls], dtype=torch.int64, device=device)} for _, b, ls in batch]
        loss_dict = model(imgs, targets)
        loss = sum(loss_dict.values())
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(batch)
    sched.step()
    losses.append(total / len(train))
    print(f'epoch {ep + 1}/{EPOCHS}: loss {losses[-1]:.4f}  ({time.time() - t0:.0f} s)')
torch.save(model.state_dict(), 'frcnn_custom.pth')

model.eval()
preds, gts, shown = [], [], []
with torch.no_grad():
    for i, (im, b, ls) in enumerate(test):
        out = model([to_tensor(im).to(device)])[0]
        gts.append((b, ls))
        keep = out['scores'] >= 0.05                      # low threshold for AP, SCORE for drawing
        for box, s, l in zip(out['boxes'][keep].cpu().numpy(), out['scores'][keep].cpu().numpy(), out['labels'][keep].cpu().numpy()):
            preds.append((i, float(s), box.tolist(), classes[int(l) - 1]))
        if len(shown) < 4:
            vis = im.copy()
            for gb in b:
                cv2.rectangle(vis, (int(gb[0]), int(gb[1])), (int(gb[2]), int(gb[3])), (0, 255, 0), 1)
            for box, s, l in zip(out['boxes'], out['scores'], out['labels']):
                if s >= SCORE:
                    x1, y1, x2, y2 = map(int, box.tolist())
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(vis, f'{classes[int(l) - 1]} {float(s):.2f}', (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
            shown.append(vis)

print(f'\nTest set ({len(test)} images), average precision at IoU 0.5:')
aps = {}
for c in classes:
    aps[c] = average_precision(preds, gts, c)
    print(f'  {c:<12} AP = {aps[c]:.3f}')
valid = [v for v in aps.values() if not np.isnan(v)]
print(f'  mAP@0.5 = {np.mean(valid):.3f}')

fig, axes = plt.subplots(1, len(shown) + 1, figsize=(5 * (len(shown) + 1), 5))
axes[0].plot(range(1, EPOCHS + 1), losses, 'o-'); axes[0].set_title('Training loss'); axes[0].set_xlabel('epoch')
for ax, vis in zip(axes[1:], shown):
    ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)); ax.axis('off')
    ax.set_title('red = prediction, green = ground truth', fontsize=10)
fig.suptitle(f'Faster R-CNN on {dname}: mAP@0.5 = {np.mean(valid):.3f}')
plt.tight_layout()
plt.savefig('L08-T01_result.png', dpi=100, bbox_inches='tight')
plt.show()
