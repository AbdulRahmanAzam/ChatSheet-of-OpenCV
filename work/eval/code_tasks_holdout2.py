"""FROZEN second hold-out of custom coding tasks (written 2026-12-03, BEFORE the retrieval/pitfall changes
to codegen.py; never tune on these). Same format as code_tasks.py. Run:

    python work/eval_codegen.py --tasks=code_tasks_holdout2

The first set (code_tasks.py) is now SEEN: its failures were inspected while designing the retrieval changes.
"""
import cv2 as cv
import numpy as np

R = np.random.default_rng(11)


def shapes():
    img = np.zeros((300, 500, 3), np.uint8)
    for pts in ([(40, 120), (100, 20), (160, 120)], [(200, 260), (260, 160), (320, 260)]):
        cv.fillPoly(img, [np.int32(pts)], (255, 255, 255))
    for x, y in [(200, 30), (340, 40), (40, 180)]:
        cv.rectangle(img, (x, y), (x + 70, y + 70), (255, 255, 255), -1)
    cv.circle(img, (430, 220), 45, (255, 255, 255), -1)
    return img


def reddish():
    img = np.full((120, 160, 3), (30, 40, 200), np.uint8)
    return np.clip(img.astype(np.int16) + R.normal(0, 5, img.shape).astype(np.int16), 0, 255).astype(np.uint8)


def rect_img():
    img = np.zeros((200, 200, 3), np.uint8)
    cv.rectangle(img, (50, 60), (150, 140), (255, 255, 255), -1)
    return img


def odd_size():
    return np.full((241, 321, 3), 77, np.uint8)


def blob():
    img = np.zeros((240, 320, 3), np.uint8)
    cv.circle(img, (210, 90), 40, (255, 255, 255), -1)
    return img


def low_contrast():
    g = np.tile(np.linspace(100, 140, 256), (100, 1)).astype(np.uint8)
    return cv.cvtColor(g, cv.COLOR_GRAY2BGR)


def noisy_square():
    img = np.zeros((200, 200, 3), np.uint8)
    cv.rectangle(img, (60, 60), (140, 140), (255, 255, 255), -1)
    ys, xs = R.integers(0, 200, 150), R.integers(0, 200, 150)
    img[ys, xs] = 255
    return img


def holed():
    img = np.zeros((200, 300, 3), np.uint8)
    cv.rectangle(img, (20, 40), (280, 160), (255, 255, 255), -1)
    for x in (70, 150, 230):
        cv.circle(img, (x, 100), 25, (0, 0, 0), -1)
    return img


def bar():
    img = np.zeros((200, 300, 3), np.uint8)
    cv.rectangle(img, (40, 70), (189, 119), (255, 255, 255), -1)      # 150 x 50
    return img


def dot():
    img = np.zeros((100, 100, 3), np.uint8)
    img[10:15, 20:25] = 255
    return img


def salt_dark():
    img = np.full((150, 150, 3), 40, np.uint8)
    ys, xs = R.integers(0, 150, 300), R.integers(0, 150, 300)
    img[ys, xs] = 255
    return img


def texture(h, w, seed):
    r = np.random.default_rng(seed)
    img = np.full((h, w, 3), 128, np.uint8)
    for _ in range(h * w // 700):
        color = tuple(int(c) for c in r.integers(0, 256, 3))
        x, y = int(r.integers(0, w)), int(r.integers(0, h))
        cv.circle(img, (x, y), int(r.integers(4, 20)), color, -1) if r.random() < .5 else \
            cv.rectangle(img, (x, y), (x + int(r.integers(5, 30)), y + int(r.integers(5, 30))), color, -1)
    return img


def rotated_pair():
    a = texture(300, 300, 5)
    M = cv.getRotationMatrix2D((150, 150), 30, 1.0)
    return a, cv.warpAffine(a, M, (300, 300))


def stripes():
    img = np.zeros((200, 200, 3), np.uint8)
    for x in range(0, 200, 20):
        img[:, x:x + 10] = 255
    return img


def circle_img():
    img = np.zeros((200, 200, 3), np.uint8)
    cv.circle(img, (100, 100), 50, (255, 255, 255), -1)
    return img


def tone():
    t = np.arange(256)
    return np.sin(2 * np.pi * 7 * t / 256) + 0.3 * np.sin(2 * np.pi * 30 * t / 256) + R.normal(0, 0.05, 256)


def red_green():
    img = np.full((200, 400, 3), 128, np.uint8)
    cv.circle(img, (60, 100), 35, (0, 0, 230), -1)        # red, hue near 0
    cv.circle(img, (190, 100), 35, (60, 20, 220), -1)     # red-magenta, hue near 175
    cv.circle(img, (320, 100), 35, (0, 200, 0), -1)       # green
    return img


def hline():
    img = np.zeros((200, 300, 3), np.uint8)
    cv.line(img, (0, 120), (299, 120), (255, 255, 255), 1)
    cv.line(img, (50, 40), (120, 40), (255, 255, 255), 1)
    return img


near = lambda a, b, tol: abs(float(a) - float(b)) <= tol

TASKS = [
    dict(id='shape_counts', sig='solve(img)',
         prompt='Write solve(img) that finds the white shapes with contours and approxPolyDP and returns a dict with '
                '"triangles" and "rectangles" (how many of each).',
         make=lambda: (shapes(),), check=lambda r: r['triangles'] == 2 and r['rectangles'] == 3),
    dict(id='dominant_channel', sig='solve(img)',
         prompt='Write solve(img) that returns "red", "green" or "blue": the colour channel with the highest mean '
                'value in the BGR image.',
         make=lambda: (reddish(),), check=lambda r: r == 'red'),
    dict(id='edge_percent', sig='solve(img)',
         prompt='Write solve(img) that runs Canny edge detection on the grayscale image and returns the percentage '
                '(0-100) of pixels that are edge pixels.',
         make=lambda: (rect_img(),), check=lambda r: 0.5 <= float(r) <= 2.5),
    dict(id='half_size', sig='solve(img)',
         prompt='Write solve(img) that shrinks the image to half its width and half its height (integer division) '
                'using INTER_AREA and returns the result.',
         make=lambda: (odd_size(),), check=lambda r: r.shape[:2] == (120, 160)),
    dict(id='centroid', sig='solve(img)',
         prompt='Write solve(img) that returns the centroid (cx, cy) of the white object using image moments.',
         make=lambda: (blob(),), check=lambda r: near(r[0], 210, 1.5) and near(r[1], 90, 1.5)),
    dict(id='equalize_range', sig='solve(img)',
         prompt='Write solve(img) that applies histogram equalization to the grayscale image and returns a tuple '
                '(min, max) of the equalized pixel values.',
         make=lambda: (low_contrast(),), check=lambda r: int(r[1]) - int(r[0]) >= 200),
    dict(id='opening_components', sig='solve(img)',
         prompt='Write solve(img) that removes small white noise dots with a morphological opening and returns the '
                'number of white connected components that remain (background not counted).',
         make=lambda: (noisy_square(),), check=lambda r: r == 1),
    dict(id='hole_count', sig='solve(img)',
         prompt='Write solve(img) that returns the number of holes inside the white shape, using findContours with '
                'a contour hierarchy.',
         make=lambda: (holed(),), check=lambda r: r == 3),
    dict(id='aspect_ratio', sig='solve(img)',
         prompt='Write solve(img) that returns the aspect ratio (width / height) of the bounding rectangle of the '
                'largest white object.',
         make=lambda: (bar(),), check=lambda r: near(r, 3.0, 0.1)),
    dict(id='map_point', sig='solve(src, dst, point)',
         prompt='Write solve(src, dst, point) where src and dst are lists of four (x, y) points. Compute the '
                'perspective transform that maps src to dst and return the mapped (x, y) of point.',
         make=lambda: ([[0, 0], [100, 0], [100, 100], [0, 100]], [[10, 20], [210, 20], [210, 220], [10, 220]], [50, 25]),
         check=lambda r: near(np.ravel(r)[0], 110, 0.5) and near(np.ravel(r)[1], 70, 0.5)),
    dict(id='translate', sig='solve(img)',
         prompt='Write solve(img) that shifts the image 30 pixels to the right and 20 pixels down with warpAffine '
                '(same output size) and returns the shifted image.',
         make=lambda: (dot(),), check=lambda r: r.shape == (100, 100, 3) and r[32, 52].min() == 255 and r[12, 22].max() == 0),
    dict(id='median_salt', sig='solve(img)',
         prompt='Write solve(img) that removes salt noise from the grayscale image with a 3x3 median filter and '
                'returns how many pixels are still exactly 255.',
         make=lambda: (salt_dark(),), check=lambda r: int(r) <= 5),
    dict(id='orb_rotated', sig='solve(a, b)',
         prompt='Write solve(a, b) that matches ORB features between the two images with a brute-force Hamming '
                'matcher (crossCheck=True) and returns the number of matches whose distance is below 40.',
         make=lambda: rotated_pair(), check=lambda r: int(r) >= 20),
    dict(id='sobel_compare', sig='solve(img)',
         prompt='Write solve(img) that computes Sobel gradients of the grayscale image and returns a dict with "gx" '
                'and "gy": the mean absolute gradient in x and in y.',
         make=lambda: (stripes(),), check=lambda r: float(r['gx']) > 10 * float(r['gy']) + 1),
    dict(id='circle_perimeter', sig='solve(img)',
         prompt='Write solve(img) that returns the perimeter (arc length) of the contour of the white object.',
         make=lambda: (circle_img(),), check=lambda r: near(r, 2 * np.pi * 50, 25)),
    dict(id='fft_peak', sig='solve(signal)',
         prompt='Write solve(signal) that takes a 1-D numpy array and returns the index of the strongest frequency '
                'in its FFT magnitude, ignoring the zero-frequency (DC) term and the negative frequencies.',
         make=lambda: (tone(),), check=lambda r: int(r) == 7),
    dict(id='red_count', sig='solve(img)',
         prompt='Write solve(img) that counts the red objects in the image using HSV thresholds and contours, and '
                'returns the count.',
         make=lambda: (red_green(),), check=lambda r: int(r) == 2),
    dict(id='busiest_row', sig='solve(img)',
         prompt='Write solve(img) that returns the row index (y) that contains the most white pixels.',
         make=lambda: (hline(),), check=lambda r: int(r) == 120),
]
