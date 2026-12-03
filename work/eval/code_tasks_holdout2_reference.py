"""Reference solutions proving every task in code_tasks_holdout2.py is solvable and its check is right
(not shown to the generator)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import cv2 as cv
import numpy as np
import code_tasks_holdout2 as C

g = lambda i: cv.cvtColor(i, cv.COLOR_BGR2GRAY)


def mask(img):
    return cv.threshold(g(img), 127, 255, cv.THRESH_BINARY)[1]


def cnts(img):
    return cv.findContours(mask(img), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]


def shape_counts(img):
    n = [len(cv.approxPolyDP(c, 0.04 * cv.arcLength(c, True), True)) for c in cnts(img)]
    return dict(triangles=n.count(3), rectangles=n.count(4))


def holes(img):
    cs, h = cv.findContours(mask(img), cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    return int((h[0][:, 3] >= 0).sum())


def orb(a, b):
    o = cv.ORB_create(1000)
    _, d1 = o.detectAndCompute(g(a), None)
    _, d2 = o.detectAndCompute(g(b), None)
    m = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=True).match(d1, d2)
    return sum(x.distance < 40 for x in m)


def red_count(img):
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    m = cv.inRange(hsv, (0, 100, 80), (10, 255, 255)) | cv.inRange(hsv, (160, 100, 80), (180, 255, 255))
    return len(cv.findContours(m, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0])


def opening(img):
    m = cv.morphologyEx(mask(img), cv.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return cv.connectedComponents(m)[0] - 1


REF = {
    'shape_counts': shape_counts,
    'dominant_channel': lambda img: ['blue', 'green', 'red'][int(np.argmax(img.reshape(-1, 3).mean(0)))],
    'edge_percent': lambda img: 100 * (cv.Canny(g(img), 100, 200) > 0).mean(),
    'half_size': lambda img: cv.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv.INTER_AREA),
    'centroid': lambda img: (lambda m: (m['m10'] / m['m00'], m['m01'] / m['m00']))(cv.moments(mask(img))),
    'equalize_range': lambda img: (lambda e: (int(e.min()), int(e.max())))(cv.equalizeHist(g(img))),
    'opening_components': opening,
    'hole_count': holes,
    'aspect_ratio': lambda img: (lambda r: r[2] / r[3])(cv.boundingRect(max(cnts(img), key=cv.contourArea))),
    'map_point': lambda s, d, p: cv.perspectiveTransform(np.float32([[p]]), cv.getPerspectiveTransform(np.float32(s), np.float32(d)))[0, 0],
    'translate': lambda img: cv.warpAffine(img, np.float32([[1, 0, 30], [0, 1, 20]]), (img.shape[1], img.shape[0])),
    'median_salt': lambda img: int((cv.medianBlur(g(img), 3) == 255).sum()),
    'orb_rotated': orb,
    'sobel_compare': lambda img: dict(gx=np.abs(cv.Sobel(g(img), cv.CV_64F, 1, 0)).mean(), gy=np.abs(cv.Sobel(g(img), cv.CV_64F, 0, 1)).mean()),
    'circle_perimeter': lambda img: cv.arcLength(cnts(img)[0], True),
    'fft_peak': lambda s: int(np.argmax(np.abs(np.fft.rfft(s))[1:]) + 1),
    'red_count': red_count,
    'busiest_row': lambda img: int(np.argmax((g(img) > 127).sum(1))),
}

if __name__ == '__main__':
    ok = 0
    for t in C.TASKS:
        try:
            r = REF[t['id']](*t['make']())
            good = bool(t['check'](r))
        except Exception as e:
            good, r = False, f'{type(e).__name__}: {e}'
        ok += good
        print('OK ' if good else 'BAD', t['id'], '' if good else str(r)[:150])
    print(f'{ok}/{len(C.TASKS)} reference solutions pass')
