"""Lab 04 Task: Texture Analysis for Material Classification (code and description)

Run: python L04_T01.py <wood image> <metal image> <fabric image>
     (any three texture photos; each file is one material class, named after the file)

Approach:
1. Each image is a material class. It is split into 64x64 patches; half of the patches (chessboard
   pattern) are the "training" examples, the other half are held out for testing.
2. Technique 1, LBP (Local Binary Pattern, P=8, R=1, uniform): every pixel compares its 8 neighbours with
   itself and writes an 8-bit code; the 10-bin histogram of uniform codes describes the micro-texture.
3. Technique 2, HOG (Histogram of Oriented Gradients): gradient orientations in 8x8 cells, 9 bins,
   normalised over 2x2-cell blocks; describes the direction structure (grain, weave lines).
4. Technique 3 (support), Gabor energy: mean response of 4 orientations x 2 wavelengths.
5. A 1-nearest-neighbour classifier (chi-square distance for LBP, Euclidean for HOG/Gabor) labels every
   held-out patch; the accuracy per technique and the confusion table are printed.

Answers:
- Techniques and how they work: LBP thresholds each 3x3 neighbourhood at the centre value and histograms
  the binary codes, so it captures fine texture (fabric weave, metal brushing, wood pores) and is invariant
  to monotonic brightness changes. HOG histograms gradient directions in cells, so it captures oriented
  structure such as wood grain or the regular warp/weft lines of fabric. Gabor filters respond to a chosen
  frequency and orientation, matching periodic patterns (woven fabric, machined metal).
- Suitable textures: LBP - fine, random micro-texture (fabric fibres, sand-blasted metal, stone); HOG -
  textures with dominant directions (wood grain, brushed metal); Gabor - periodic patterns (weaves, knurling).
- Advantages: LBP is fast, has few parameters and is robust to lighting; HOG is robust to small shifts and
  contrast changes and encodes direction; Gabor separates scale and orientation explicitly.
- Limitations: LBP is sensitive to noise and to rotation (unless rotation-invariant codes are used) and
  misses large-scale structure; HOG is not rotation invariant (rotated wood grain looks like a new class)
  and depends on scale; Gabor needs a filter bank to be tuned and is slower. None of them sees colour
  (rusted vs clean metal) and all need labelled examples of each material under similar viewing conditions.
"""
import sys
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

PATCH = 64


def lbp(gray):
    """Uniform LBP codes (0..8 uniform, 9 = non-uniform) and the normalised 10-bin histogram."""
    g = gray.astype(np.int16)
    c = g[1:-1, 1:-1]
    shifts = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    bits = np.stack([(g[1 + dy:g.shape[0] - 1 + dy, 1 + dx:g.shape[1] - 1 + dx] >= c) for dy, dx in shifts]).astype(np.uint8)
    transitions = (bits != np.roll(bits, 1, axis=0)).sum(0)
    codes = np.where(transitions <= 2, bits.sum(0), 9).astype(np.uint8)
    hist = np.bincount(codes.ravel(), minlength=10).astype(np.float32)
    return codes, hist / hist.sum()


HOG = cv2.HOGDescriptor((PATCH, PATCH), (16, 16), (8, 8), (8, 8), 9)
GABORS = [cv2.getGaborKernel((21, 21), 4.0, th, lam, 0.5, 0) for th in np.arange(0, np.pi, np.pi / 4) for lam in (6, 12)]


def features(patch):
    return {'LBP': lbp(patch)[1],
            'HOG': HOG.compute(patch).ravel(),
            'Gabor': np.array([np.abs(cv2.filter2D(patch.astype(np.float32), -1, k)).mean() for k in GABORS]) / 255}


def distance(name, a, b):
    if name == 'LBP':
        return 0.5 * np.sum((a - b) ** 2 / (a + b + 1e-9))      # chi-square for histograms
    return np.linalg.norm(a - b)


paths = sys.argv[1:] or ['wood.jpg', 'metal.jpg', 'fabric.jpg']
classes, images = [], []
for p in paths:
    g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if g is None:
        print(f'Error: could not load {p}')
        sys.exit(1)
    s = 512 / max(g.shape)
    images.append(cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
    classes.append(Path(p).stem)

train, test = [], []
for label, g in zip(classes, images):
    for i, y in enumerate(range(0, g.shape[0] - PATCH + 1, PATCH)):
        for j, x in enumerate(range(0, g.shape[1] - PATCH + 1, PATCH)):
            (train if (i + j) % 2 == 0 else test).append((label, features(g[y:y + PATCH, x:x + PATCH])))

print(f'{len(train)} training patches, {len(test)} test patches, classes: {classes}')
print(f'{"technique":<8} accuracy   confusion (rows = true, cols = predicted: {", ".join(classes)})')
for name in ('LBP', 'HOG', 'Gabor'):
    conf = np.zeros((len(classes), len(classes)), int)
    for label, f in test:
        pred = min(train, key=lambda t: distance(name, f[name], t[1][name]))[0]
        conf[classes.index(label), classes.index(pred)] += 1
    print(f'{name:<8} {np.trace(conf) / conf.sum():8.1%}   {conf.tolist()}')

print('\nLBP histogram distance between whole images (chi-square):')
hists = [lbp(g)[1] for g in images]
for a, ha in zip(classes, hists):
    print(f'  {a:<14}' + ' '.join(f'{distance("LBP", ha, hb):7.3f}' for hb in hists))

fig, axes = plt.subplots(len(images), 4, figsize=(17, 4.2 * len(images)), squeeze=False)
for row, (label, g) in enumerate(zip(classes, images)):
    codes, h = lbp(g)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    axes[row, 0].imshow(g, cmap='gray'); axes[row, 0].set_title(f'{label}')
    axes[row, 1].imshow(codes, cmap='nipy_spectral'); axes[row, 1].set_title('LBP codes')
    axes[row, 2].bar(range(10), h, color='teal'); axes[row, 2].set_title('LBP uniform histogram')
    axes[row, 3].hist((ang % 180).ravel(), bins=9, weights=mag.ravel(), color='darkorange')
    axes[row, 3].set_title('Gradient orientation histogram (HOG idea)')
    axes[row, 0].axis('off'); axes[row, 1].axis('off')
plt.tight_layout()
plt.savefig('L04-T01_result.png', dpi=100, bbox_inches='tight')
plt.show()
