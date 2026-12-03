"""Region proposals with selective search (the first stage of R-CNN)

Asks: region proposals with selective search; selective search opencv contrib; rcnn region proposal stage
Run: python rcnn_selective.py <image>      (opencv-contrib-python 4.x has the built-in version)

How it works: selective search over-segments the image and greedily merges the two most similar neighbouring
regions (colour, size, fill) until one region is left; every region formed along the way gives a box. R-CNN
took ~2000 such boxes, warped each to 227x227, ran a CNN on it and classified the features with SVMs.
OpenCV 4.x contrib: cv2.ximgproc.segmentation.createSelectiveSearchSegmentation() (setBaseImage,
switchToSelectiveSearchFast, process). Where that is missing (plain opencv-python, or OpenCV 5 builds without
it) the script runs its own small version of the same hierarchical grouping in NumPy.
"""
import sys
import cv2
import numpy as np


def own_selective_search(img, k=24, small=160):
    """Hierarchical grouping: k-means colour regions -> connected pieces -> merge most similar neighbours."""
    s = small / max(img.shape[:2])
    im = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (5, 5), 0), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    _, lbl, _ = cv2.kmeans(lab, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0), 2,
                           cv2.KMEANS_PP_CENTERS)
    lbl = lbl.reshape(im.shape[:2])
    seg = np.zeros(lbl.shape, np.int32)
    nxt = 0
    for c in range(k):                                     # split every colour cluster into connected pieces
        n, cc = cv2.connectedComponents((lbl == c).astype(np.uint8))
        seg[cc > 0] = cc[cc > 0] + nxt - 1
        nxt += n - 1
    labf = lab.reshape(*lbl.shape, 3)
    regions = {}
    for r in range(nxt):
        ys, xs = np.nonzero(seg == r)
        if len(ys):
            regions[r] = dict(size=len(ys), col=labf[ys, xs].mean(0), box=[xs.min(), ys.min(), xs.max(), ys.max()])
    pairs = set()                                          # neighbouring regions (right / down pixel pairs)
    for a, b in ((seg[:, :-1], seg[:, 1:]), (seg[:-1, :], seg[1:, :])):
        m = a != b
        pairs |= {(min(x, y), max(x, y)) for x, y in zip(a[m].tolist(), b[m].tolist())}
    total = seg.size
    boxes = [r['box'][:] for r in regions.values()]

    def sim(a, b):
        ra, rb = regions[a], regions[b]
        colour = 1 - np.linalg.norm(ra['col'] - rb['col']) / 255
        size = 1 - (ra['size'] + rb['size']) / total
        x0, y0 = min(ra['box'][0], rb['box'][0]), min(ra['box'][1], rb['box'][1])
        x1, y1 = max(ra['box'][2], rb['box'][2]), max(ra['box'][3], rb['box'][3])
        fill = 1 - ((x1 - x0 + 1) * (y1 - y0 + 1) - ra['size'] - rb['size']) / total
        return colour + size + fill

    S = {p: sim(*p) for p in pairs}
    nid = max(regions) + 1
    while S:
        a, b = max(S, key=S.get)
        ra, rb = regions.pop(a), regions.pop(b)
        n = ra['size'] + rb['size']
        regions[nid] = dict(size=n, col=(ra['col'] * ra['size'] + rb['col'] * rb['size']) / n,
                            box=[min(ra['box'][0], rb['box'][0]), min(ra['box'][1], rb['box'][1]),
                                 max(ra['box'][2], rb['box'][2]), max(ra['box'][3], rb['box'][3])])
        boxes.append(regions[nid]['box'][:])
        neigh = {x for p in S if a in p or b in p for x in p} - {a, b}
        S = {p: v for p, v in S.items() if a not in p and b not in p}
        for x in neigh:
            S[(min(x, nid), max(x, nid))] = sim(x, nid)
        nid += 1
    out = []                                               # back to full resolution as (x, y, w, h)
    for x0, y0, x1, y1 in reversed(boxes):                 # large (late) regions first
        w, h = (x1 - x0 + 1) / s, (y1 - y0 + 1) / s
        if w * h >= 0.002 * img.shape[0] * img.shape[1]:
            out.append((int(x0 / s), int(y0 / s), int(w), int(h)))
    return list(dict.fromkeys(out))


path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
scale = 500 / max(img.shape[:2])
img = cv2.resize(img, None, fx=min(1, scale), fy=min(1, scale))
seg_mod = getattr(getattr(cv2, 'ximgproc', None), 'segmentation', None)
if seg_mod is not None and hasattr(seg_mod, 'createSelectiveSearchSegmentation'):
    ss = seg_mod.createSelectiveSearchSegmentation()
    ss.setBaseImage(img)
    ss.switchToSelectiveSearchFast()
    rects = ss.process()                       # (x, y, w, h) proposals
    how = 'OpenCV selective search (fast)'
else:
    rects = own_selective_search(img)
    how = 'selective search (own NumPy version; OpenCV contrib version not available)'
print(f'{how}: {len(rects)} proposals; first 5: {[tuple(map(int, r)) for r in rects[:5]]}')
out = img.copy()
for x, y, w, h in rects[:100]:
    cv2.rectangle(out, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 1)
cv2.imwrite('proposals.jpg', out)
