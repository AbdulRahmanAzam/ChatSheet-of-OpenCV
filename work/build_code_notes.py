"""Write records/code_notes.jsonl: short, general OpenCV/NumPy usage rules that small code models get wrong.

Each note: id, words (question words that trigger it), funcs (OpenCV/NumPy names that trigger it when they
appear in the question or in the retrieved reference code), note (the rule, with the correct call).
codegen.py retrieves the matching notes into the prompt. These are standard API facts (OpenCV 4 docs), not
answers to any eval task.

    python work/build_code_notes.py
"""
import json
from pathlib import Path

from cvpaths import KB

N = [
    # ---- arrays, types, coordinates
    ('uint8_math', 'difference diff subtract change compare minus absolute', 'subtract absdiff',
     'uint8 arithmetic wraps around (10 - 20 = 246). For a difference of two images use cv.absdiff(a, b), or '
     'convert first: a.astype(np.int16) - b.astype(np.int16).'),
    ('array_truth', 'if whether check true false', '',
     'Never write `if array:` or `if a == b:` with numpy arrays (ValueError: truth value is ambiguous). Use '
     '(a == b).all(), mask.any(), np.count_nonzero(mask) > 0, or compare a single number.'),
    ('shape_order', 'width height size rows cols columns pixel shape resize crop', 'resize warpAffine warpPerspective',
     'img.shape is (height, width[, channels]); index pixels as img[y, x] with 0 <= y < height, 0 <= x < width. '
     'OpenCV sizes (dsize) are (width, height) and points are (x, y).'),
    ('bgr', 'red green blue colour color channel bgr rgb', 'split cvtColor',
     'cv2 images are BGR: channel 0 = blue, 1 = green, 2 = red. img[:, :, 2] is the red channel. Convert with '
     'cv.cvtColor(img, cv.COLOR_BGR2GRAY / COLOR_BGR2HSV / COLOR_BGR2RGB).'),
    ('gray_first', 'grayscale gray grey intensity brightness', 'cvtColor',
     'Most functions (threshold, Canny, equalizeHist, calcHist on one channel, goodFeaturesToTrack, HoughCircles) '
     'want a single-channel uint8 image: gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY).'),
    ('count_white', 'count number white nonzero pixels', 'countNonZero',
     'Number of white (non-zero) pixels in a mask: int(np.count_nonzero(mask)). cv.countNonZero(mask) only accepts a '
     'single-channel uint8 image, NOT a boolean array: for a condition such as labels == i use '
     'int(np.count_nonzero(labels == i)). np.sum(mask) is wrong: it adds 255 for every white pixel.'),
    ('percent','percentage percent fraction proportion', '',
     'Percentage of pixels = 100.0 * np.count_nonzero(mask) / mask.size (mask.size = height * width for a 2-D mask).'),
    ('return_dict', 'dict dictionary keys', '',
     'When the task asks for a dict, return a dict with exactly the key names written in the task, e.g. '
     'return {"count": int(n), "area": float(a)}. Convert numpy numbers with int() or float().'),
    # ---- geometric transforms
    ('rotate', 'rotate rotation clockwise counterclockwise anticlockwise', 'rotate getRotationMatrix2D',
     'For 90/180 degree turns use cv.rotate(img, cv.ROTATE_90_CLOCKWISE), cv.ROTATE_90_COUNTERCLOCKWISE or '
     'cv.ROTATE_180 (no cropping, size becomes (w, h)). In cv.getRotationMatrix2D(center, angle, scale) a POSITIVE '
     'angle rotates COUNTER-clockwise.'),
    ('flip', 'flip flips flipped mirror', 'flip',
     'cv.flip(img, 1) flips horizontally (left-right), cv.flip(img, 0) vertically (up-down), -1 both.'),
    ('translate', 'shift translate move translation', 'warpAffine',
     'Translation: M = np.float32([[1, 0, tx], [0, 1, ty]]); cv.warpAffine(img, M, (w, h)) where (w, h) = '
     '(img.shape[1], img.shape[0]). tx > 0 moves right, ty > 0 moves down.'),
    ('resize', 'resize scale shrink enlarge half double smaller bigger', 'resize',
     'cv.resize(img, (new_w, new_h), interpolation=cv.INTER_AREA) to shrink, INTER_LINEAR/INTER_CUBIC to enlarge; '
     'or cv.resize(img, None, fx=0.5, fy=0.5). dsize is (width, height).'),
    ('perspective', 'perspective homography warp top-down bird birds-eye document corners map', 'getPerspectiveTransform warpPerspective findHomography perspectiveTransform',
     'M = cv.getPerspectiveTransform(np.float32(src4), np.float32(dst4)) needs two float32 arrays of shape (4, 2). '
     'cv.warpPerspective(img, M, (out_w, out_h)). To map points: cv.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), M) '
     'returns shape (N, 1, 2).'),
    # ---- filtering
    ('blur', 'blur smooth smoothing gaussian denoise', 'GaussianBlur blur',
     'cv.GaussianBlur(img, (5, 5), 0): kernel size is an odd (w, h) tuple. Compare images of the same type; cast '
     'to int or use cv.absdiff before taking differences.'),
    ('median', 'median salt pepper impulse noise', 'medianBlur',
     'Salt-and-pepper noise: cv.medianBlur(img, 3); the kernel size is one odd int, not a tuple.'),
    ('sobel', 'sobel gradient derivative', 'Sobel',
     'gx = cv.Sobel(gray, cv.CV_64F, 1, 0, ksize=3) (x-derivative, responds to VERTICAL edges); '
     'gy = cv.Sobel(gray, cv.CV_64F, 0, 1, ksize=3). Use CV_64F so negative values survive, then np.abs(); '
     'magnitude = np.hypot(gx, gy), direction = np.arctan2(gy, gx).'),
    ('canny', 'canny edge edges', 'Canny',
     'edges = cv.Canny(gray, 100, 200) on a uint8 grayscale image; edge pixels are 255, others 0. Count them with '
     'np.count_nonzero(edges).'),
    ('sharpen', 'sharpen sharpening unsharp kernel filter2d', 'filter2D',
     'cv.filter2D(img, -1, kernel) applies any kernel; sharpen kernel np.array([[0,-1,0],[-1,5,-1],[0,-1,0]], np.float32).'),
    # ---- threshold, histogram
    ('otsu', 'otsu threshold binary binarize binarise', 'threshold',
     'ret, mask = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU): the FIRST return value is the '
     'threshold Otsu chose, the second is the image. Bright objects on dark background: THRESH_BINARY; dark '
     'objects on bright background: THRESH_BINARY_INV.'),
    ('adaptive', 'adaptive uneven lighting illumination', 'adaptiveThreshold',
     'cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, 11, 2): block size odd.'),
    ('hist', 'histogram frequent frequency peak bins', 'calcHist',
     'hist = cv.calcHist([gray], [0], None, [256], [0, 256]) has shape (256, 1); most frequent level = '
     'int(np.argmax(hist)). np.bincount(gray.ravel(), minlength=256) gives the same counts.'),
    ('equalize', 'equalize equalization contrast clahe', 'equalizeHist createCLAHE',
     'cv.equalizeHist(gray) needs single-channel uint8. CLAHE: cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray).'),
    # ---- colour
    ('hsv', 'hsv hue saturation colour color yellow green blue orange purple', 'inRange cvtColor',
     'OpenCV HSV: H is 0-179 (degrees / 2), S and V 0-255. Rough hues: red 0-10 and 170-179, orange 10-20, '
     'yellow 20-35, green 35-85, blue 100-130. Use S > 80 and V > 50 to ignore gray pixels. '
     'mask = cv.inRange(hsv, (h1, s1, v1), (h2, s2, v2)).'),
    ('red_hue', 'red', 'inRange',
     'Red hue wraps around: combine two ranges, mask = cv.inRange(hsv, (0, 80, 50), (10, 255, 255)) | '
     'cv.inRange(hsv, (170, 80, 50), (179, 255, 255)).'),
    # ---- contours, shapes, morphology
    ('contours', 'contour contours object objects shape shapes blob blobs count white region', 'findContours',
     'contours, hierarchy = cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE) (OpenCV 4 returns '
     'two values). The input must be a binary uint8 image with WHITE objects on black. RETR_EXTERNAL gives outer '
     'contours only.'),
    ('holes', 'hole holes inside inner nested hierarchy', 'findContours',
     'Holes: contours, h = cv.findContours(binary, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE); h has shape (1, N, 4) '
     '= [next, previous, first_child, parent]; a contour with h[0][i][3] != -1 (has a parent) is a hole.'),
    ('largest', 'largest biggest smallest area bounding box crop', 'contourArea boundingRect',
     'Largest object: c = max(contours, key=cv.contourArea). x, y, w, h = cv.boundingRect(c); crop = img[y:y+h, x:x+w]. '
     'cv.contourArea gives the area, cv.arcLength(c, True) the perimeter.'),
    ('approx', 'triangle triangles rectangle rectangles square polygon vertices approx', 'approxPolyDP',
     'Shape type: approx = cv.approxPolyDP(c, 0.04 * cv.arcLength(c, True), True); len(approx) == 3 triangle, '
     '4 rectangle/square, many (> 6) circle.'),
    ('moments', 'centroid moments', 'moments',
     'M = cv.moments(c or binary); cx = M["m10"] / M["m00"], cy = M["m01"] / M["m00"] (check M["m00"] != 0).'),
    ('morph', 'morphology morphological opening closing erode dilate erosion dilation noise dots', 'morphologyEx erode dilate',
     'k = np.ones((5, 5), np.uint8). Opening (cv.morphologyEx(m, cv.MORPH_OPEN, k)) removes small WHITE dots; '
     'closing (MORPH_CLOSE) fills small BLACK holes; erode shrinks white, dilate grows it.'),
    ('components', 'connected components component label labels', 'connectedComponents connectedComponentsWithStats',
     'n, labels = cv.connectedComponents(binary): n INCLUDES the background label 0, so objects = n - 1. '
     'connectedComponentsWithStats also returns stats (x, y, w, h, area) and centroids.'),
    ('watershed', 'watershed touching overlapping separate', 'watershed distanceTransform',
     'Watershed: dist = cv.distanceTransform(binary, cv.DIST_L2, 5); sure_fg = (dist > 0.5 * dist.max()).astype(np.uint8); '
     'n, markers = cv.connectedComponents(sure_fg); markers = markers + 1; markers[(binary > 0) & (sure_fg == 0)] = 0 '
     '(unknown); markers = cv.watershed(img_bgr, markers.astype(np.int32)); objects = labels > 1 in markers.'),
    # ---- lines, circles, corners
    ('houghlinesp', 'line lines segment segments hough horizontal vertical longest length', 'HoughLinesP',
     'segs = cv.HoughLinesP(edges, 1, np.pi / 180, 50, minLineLength=30, maxLineGap=10) returns None when nothing '
     'is found, else shape (N, 1, 4). Flatten it before looping: for x1, y1, x2, y2 in segs.reshape(-1, 4). '
     'Length = np.hypot(x2 - x1, y2 - y1). Angle = '
     'abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))): near 0 or 180 is horizontal, near 90 is vertical.'),
    ('houghcircles', 'circle circles coin coins round radius hough', 'HoughCircles',
     'c = cv.HoughCircles(cv.GaussianBlur(gray, (9, 9), 2), cv.HOUGH_GRADIENT, dp=1, minDist=40, '
     'param1=100, param2=30, minRadius=15, maxRadius=80) returns None or shape (1, N, 3). Take circles = c[0] '
     '(shape (N, 3): x, y, r); count = len(circles), largest radius = float(circles[:, 2].max()). Lower param2 finds '
     'more circles.'),
    ('corners', 'corner corners harris shi-tomasi good features', 'goodFeaturesToTrack cornerHarris',
     'pts = cv.goodFeaturesToTrack(gray, maxCorners=100, qualityLevel=0.01, minDistance=10) returns None or shape '
     '(N, 1, 2) float32: pts.reshape(-1, 2) gives (N, 2) of x, y. cv.cornerHarris(np.float32(gray), 2, 3, 0.04) returns a response map; threshold it at '
     '0.01 * max.'),
    # ---- features
    ('sift', 'sift feature features keypoint keypoints descriptor matching ratio', 'SIFT_create knnMatch',
     'sift = cv.SIFT_create(); kp, des = sift.detectAndCompute(gray, None) (des may be None). '
     'matches = cv.BFMatcher(cv.NORM_L2).knnMatch(des1, des2, k=2); good = [m for m, n in matches if m.distance < 0.75 * n.distance]; '
     'object found if len(good) >= 10.'),
    ('orb', 'orb brief hamming binary descriptor', 'ORB_create BFMatcher',
     'orb = cv.ORB_create(1000); ORB descriptors are binary: use cv.BFMatcher(cv.NORM_HAMMING, crossCheck=True).match(d1, d2) '
     '(with crossCheck use match, not knnMatch). Smaller distance = better match.'),
    # ---- clustering, signals
    ('kmeans', 'kmeans k-means cluster clusters clustering quantize', 'kmeans',
     'data = img.reshape(-1, 3).astype(np.float32) (or gray.reshape(-1, 1)); criteria = (cv.TERM_CRITERIA_EPS + '
     'cv.TERM_CRITERIA_MAX_ITER, 20, 1.0); compactness, labels, centers = cv.kmeans(data, K, None, criteria, 5, '
     'cv.KMEANS_PP_CENTERS). centers has shape (K, channels).'),
    ('fft', 'fft fourier frequency frequencies spectrum dominant', 'fft',
     'For a real 1-D signal: spec = np.abs(np.fft.rfft(x)) holds only non-negative frequencies; spec[0] is the DC '
     '(mean) term, so the strongest frequency is 1 + np.argmax(spec[1:]). For images: np.fft.fftshift(np.fft.fft2(gray)).'),
    ('stats', 'standard deviation std outlier outliers spike spikes anomaly', '',
     'z = (x - x.mean()) / x.std(); outlier indices = np.where(np.abs(z) > 3)[0].tolist() (already sorted).'),
    ('rows_cols', 'row rows column columns per-row projection', '',
     'Per-row counts: np.count_nonzero(mask, axis=1) (one value per row y); per-column: axis=0. np.argmax gives the index.'),
    ('quadrants', 'quadrant quadrants half halves split top bottom left right', '',
     'h, w = gray.shape; top-left = gray[:h//2, :w//2], top-right = gray[:h//2, w//2:], bottom-left = gray[h//2:, :w//2], '
     'bottom-right = gray[h//2:, w//2:]; mean with float(region.mean()).'),
]


def main():
    out = KB / 'records' / 'code_notes.jsonl'
    rows = [dict(id='note:' + i, words=w.split(), funcs=f.split(), note=n) for i, w, f, n in N]
    out.write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n', encoding='utf-8')
    print(f'{len(rows)} notes -> {out}')


if __name__ == '__main__':
    main()
