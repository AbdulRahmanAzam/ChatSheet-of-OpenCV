"""Lab 09 Task 4: Which Model (YOLO, SSD, RetinaNet) Is Best for Each Use Case?

Run: python L09_T04.py [L09-T03_metrics.csv]
     (run L09_T03.py first: the discussion is checked against YOUR measured speed and size)

Approach:
1. Read the Task 3 measurements (FPS, ms per frame, model size, objects found, mean confidence).
2. Rank the models for the three use cases with a simple rule each:
   - real-time detection: highest FPS (>= 15-20 FPS counts as real time);
   - small objects: most objects found per frame at the same confidence threshold plus the mean
     confidence (an architecture with a feature pyramid helps - see the answer);
   - resource-limited (CPU-only): smallest model size and lowest time per frame together.
3. Print the ranking and draw a radar-style summary (normalised scores per use case).
Without the CSV the script prints the discussion only and draws it as a table.

Answers:
- Real-time detection: YOLO. It is a one-stage detector designed for speed (one network pass over a
  grid, no region proposals); modern YOLO versions (v5/v8/v11 nano/small) reach real-time FPS even on
  CPUs and over 100 FPS on a GPU. SSD is also one-stage and fast; RetinaNet is the slowest (ResNet-50
  + FPN at high input resolution).
- Small object recognition: RetinaNet. Its Feature Pyramid Network predicts from high-resolution
  feature maps, and focal loss keeps the many easy background anchors from swamping the few small
  objects during training. YOLOv3 also predicts at 3 scales and is a good second; SSD300 is weakest
  (300x300 input, small objects shrink to a few pixels; its early feature maps are shallow).
- Resource-limited, CPU-only systems: a small one-stage model - YOLO nano/tiny (e.g. yolov8n,
  yolov3-tiny) or SSD-MobileNet (SSDlite). They have a few million parameters (a few MB) and run at
  usable FPS on a CPU or a Raspberry Pi; RetinaNet (~34 M parameters, ~130 MB) is too heavy.
- Trade-off: accuracy (RetinaNet) vs speed (YOLO) vs memory (SSD-MobileNet / YOLO-nano). The measured
  table decides for a given computer.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

DISCUSSION = [('Real-time detection', 'YOLO', 'one-stage, single pass over a grid, highest FPS'),
              ('Small object recognition', 'RetinaNet', 'FPN high-resolution maps + focal loss'),
              ('Resource-limited (CPU-only)', 'YOLO-nano/tiny or SSD-MobileNet', 'few M parameters, fast on CPU')]

path = sys.argv[1] if len(sys.argv) > 1 else 'L09-T03_metrics.csv'
if os.path.exists(path):
    import csv
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in r:
            if k != 'model':
                r[k] = float(r[k])
    names = [r['model'] for r in rows]

    def norm(vals, higher_better=True):
        v = np.array(vals, float)
        s = (v - v.min()) / (v.max() - v.min() + 1e-9)
        return s if higher_better else 1 - s

    scores = {
        'Real-time (FPS)': norm([r['FPS'] for r in rows]),
        'Small objects (objects found x confidence)': norm([r['objects_per_frame'] * r['mean_conf'] for r in rows]),
        'CPU / low memory (size + time)': (norm([r['size_MB'] for r in rows], False) + norm([r['ms_per_frame'] for r in rows], False)) / 2,
    }
    print(f'{"model":<14}{"FPS":>8}{"ms/frame":>10}{"size MB":>9}{"obj/frame":>11}{"mean conf":>11}')
    for r in rows:
        print(f'{r["model"]:<14}{r["FPS"]:>8.1f}{r["ms_per_frame"]:>10.0f}{r["size_MB"]:>9.1f}{r["objects_per_frame"]:>11.1f}{r["mean_conf"]:>11.2f}')
    print()
    for case, s in scores.items():
        order = np.argsort(-s)
        print(f'{case:<44} best: {names[order[0]]:<12} ranking: {" > ".join(names[i] for i in order)}')
    print('\nNote: the "small objects" score uses detections without ground truth; on a labelled dataset use '
          'mAP for small objects (COCO AP_S) instead.')
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(scores))
    for i, n in enumerate(names):
        ax.bar(x + (i - 1) * 0.27, [s[i] for s in scores.values()], 0.27, label=n)
    ax.set_xticks(x, list(scores), fontsize=10); ax.set_ylabel('normalised score (1 = best)'); ax.legend()
    ax.set_title('Which detector is best for each use case (measured in Task 3)')
else:
    print(f'{path} not found - run L09_T03.py first for measured numbers. Discussion:')
    fig, ax = plt.subplots(figsize=(12, 2.6))
    ax.axis('off')
    tbl = ax.table(cellText=[[a, b, c] for a, b, c in DISCUSSION], colLabels=['Use case', 'Best model', 'Why'],
                   loc='center', cellLoc='left', colWidths=[0.25, 0.3, 0.45])
    tbl.scale(1, 2); tbl.set_fontsize(11)
    ax.set_title('YOLO vs SSD vs RetinaNet')
for case, best, why in DISCUSSION:
    print(f'- {case}: {best} ({why})')
plt.tight_layout()
plt.savefig('L09-T04_result.png', dpi=110, bbox_inches='tight')
plt.show()
