"""Code-revision tasks: correct base code + a follow-up change request; the revised function must return the new
answer on a synthetic input. Written 2026-12-03 before codegen.revise (tasks 1-4 dev, 5-8 frozen hold-out).

    python work/eval_revise.py            (dev)      python work/eval_revise.py --holdout
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import code_tasks as A
import code_tasks_holdout2 as B

near = A.near

COINS = '''import cv2 as cv
import numpy as np


def solve(img):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    c = cv.HoughCircles(cv.GaussianBlur(gray, (9, 9), 2), cv.HOUGH_GRADIENT, 1, 50,
                        param1=100, param2=30, minRadius=20, maxRadius=60)
    return 0 if c is None else c.shape[1]
'''

BLOBS = '''import cv2 as cv
import numpy as np


def solve(img):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    _, mask = cv.threshold(gray, 127, 255, cv.THRESH_BINARY)
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    return len(contours)
'''

LINES = '''import cv2 as cv
import numpy as np


def solve(img):
    edges = cv.Canny(cv.cvtColor(img, cv.COLOR_BGR2GRAY), 50, 150)
    segs = cv.HoughLinesP(edges, 1, np.pi / 180, 50, minLineLength=40, maxLineGap=10)
    return 0 if segs is None else len(segs)
'''

HSV = '''import cv2 as cv
import numpy as np


def solve(img):
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, (20, 100, 100), (35, 255, 255))      # yellow
    return int(np.count_nonzero(mask))
'''

BROKEN = '''import cv2 as cv
import numpy as np


def solve(img):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    blurred = cv.GaussianBlur(gray, 5, 0)
    return blurred
'''

TASKS = [
    # ---- dev
    dict(id='coins_radius', base=COINS, request='now also return the radius of the largest coin: return a dict with "count" and "largest_radius"',
         make=lambda: (A.coins(),), check=lambda r: r['count'] == 5 and near(r['largest_radius'], 45, 4)),
    dict(id='blobs_area', base=BLOBS, request='change it to return the area of the largest object instead of the count',
         make=lambda: (A.blobs(),), check=lambda r: near(r, 140 * 120, 600)),
    dict(id='lines_longest', base=LINES, request='make it return the length of the longest segment instead',
         make=lambda: (A.lines_img(),), check=lambda r: near(r, 300, 15)),
    dict(id='hsv_blue', base=HSV, request='use blue instead of yellow',
         make=lambda: (A.street(),), check=lambda r: near(r, 151 * 61, 300)),
    # ---- frozen hold-out
    dict(id='blobs_bbox', base=BLOBS, request='also return the bounding boxes: return a list of (x, y, w, h) for every object, sorted by x',
         make=lambda: (A.blobs(),), check=lambda r: len(r) == 3 and near(r[0][0], 20, 2) and near(r[1][0], 150, 2)),
    dict(id='coins_min_radius', base=COINS, request='only count coins with a radius larger than 38 pixels',
         make=lambda: (A.coins(),), check=lambda r: int(r) == 2),
    dict(id='broken_blur', base=BROKEN, request='it gives an error: ksize must be a tuple. fix it',
         make=lambda: (A.rect_img(),), check=lambda r: getattr(r, 'shape', None) == (200, 200)),
    dict(id='hsv_percent', base=HSV, request='return the percentage of the image that is yellow instead of the pixel count',
         make=lambda: (A.street(),), check=lambda r: near(r, 100 * 141 * 81 / (300 * 500), 0.4)),
]
DEV = TASKS[:4]
HOLDOUT = TASKS[4:]


if __name__ == '__main__':          # the base code must run and give the OLD answer type without error
    for t in TASKS:
        ns = {}
        exec(t['base'], ns)
        try:
            print(t['id'], 'base runs ->', str(ns['solve'](*t['make']()))[:60])
        except Exception as e:
            print(t['id'], 'base fails:', type(e).__name__, e)
