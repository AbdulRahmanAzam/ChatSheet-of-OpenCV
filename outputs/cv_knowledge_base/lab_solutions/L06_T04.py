"""Lab 06 Task 4: Object Recognition in a Video Using SIFT

Run: python L06_T04.py <video file or 0 for webcam> [reference image of the object]

Approach:
1. Reference: the object photo given as the 2nd argument. Without it, the script cuts the reference
   from the video itself, like a student who photographs the object once: among the first 60 frames it
   takes the 40% x 40% window with the most SIFT keypoints (a textured object, not empty background).
2. SIFT keypoints/descriptors of the reference are computed once.
3. Each test frame (every video frame): SIFT, FLANN k-NN matching (k=2), Lowe's ratio test 0.75.
4. With >= MIN_MATCHES good matches: cv2.findHomography with RANSAC, project the reference corners
   (cv2.perspectiveTransform) and draw the bounding outline; otherwise "not found".
   RANSAC ignores wrong matches, so the object is found at other scales/orientations and when partly
   hidden, as long as enough of its keypoints remain visible.
5. Per-frame matches/inliers are recorded; the summary prints the detection rate.
Headless (CVASSIST_HEADLESS=1): first MAX_FRAMES frames, written to L06-T04_output.mp4, 4 snapshots saved.

Observations:
- The outline follows the object while it moves, rotates and changes size; detection fails when
  the object leaves the frame, is motion blurred or too small (few keypoints).
"""
import os
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt


def gray(img):
    """Grayscale copy of a frame; some videos / PNG files are already single-channel."""
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def read(cap):
    """Next frame as 3-channel BGR (single-channel sources are converted)."""
    ok, f = cap.read()
    if ok and f.ndim == 2:
        f = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
    return ok, f


RATIO = 0.75
MIN_MATCHES = 12
MAX_FRAMES = 150
HEADLESS = os.environ.get('CVASSIST_HEADLESS') == '1'

source = sys.argv[1] if len(sys.argv) > 1 else 0
cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
if not cap.isOpened():
    print(f'Error: could not open video {source}')
    sys.exit(1)
ok, first = read(cap)
if not ok:
    print('Error: the video has no frames')
    sys.exit(1)
if len(sys.argv) > 2:
    ref = cv2.imread(sys.argv[2])
    if ref is None:
        print(f'Error: could not load {sys.argv[2]}')
        sys.exit(1)
else:
    probe = cv2.SIFT_create()
    best, frames = (-1, None), [first]
    for _ in range(59):
        ok, f = read(cap)
        if not ok:
            break
        frames.append(f)
    h, w = first.shape[:2]
    bh, bw = int(0.4 * h), int(0.4 * w)
    for f in frames[::5]:
        for y in range(0, h - bh + 1, bh // 2):
            for x in range(0, w - bw + 1, bw // 2):
                k = len(probe.detect(gray(f[y:y + bh, x:x + bw]), None))
                if k > best[0]:
                    best = (k, f[y:y + bh, x:x + bw].copy())
    ref = best[1]
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ok, first = read(cap)

sift = cv2.SIFT_create()
flann = cv2.FlannBasedMatcher({'algorithm': 1, 'trees': 5}, {'checks': 50})
kr, dr = sift.detectAndCompute(gray(ref), None)
rh, rw = ref.shape[:2]
corners = np.float32([[0, 0], [rw, 0], [rw, rh], [0, rh]]).reshape(-1, 1, 2)
print(f'Reference {rw}x{rh}: {len(kr)} SIFT keypoints')


def recognise(frame):
    kf, df = sift.detectAndCompute(gray(frame), None)
    out = frame.copy()
    if df is None or len(df) < 2:
        return out, 0, 0, False
    good = [m for m, n in (p for p in flann.knnMatch(dr, df, k=2) if len(p) == 2) if m.distance < RATIO * n.distance]
    inl, found = 0, False
    if len(good) >= MIN_MATCHES:
        src = np.float32([kr[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kf[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H is not None:
            inl = int(mask.sum())
            quad = cv2.perspectiveTransform(corners, H)
            found = inl >= MIN_MATCHES and cv2.isContourConvex(np.int32(quad))
            if found:
                cv2.polylines(out, [np.int32(quad)], True, (0, 255, 0), 3)
    cv2.putText(out, f'{"FOUND" if found else "not found"}  matches {len(good)} inliers {inl}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if found else (0, 0, 255), 2)
    return out, len(good), inl, found


fps = cap.get(cv2.CAP_PROP_FPS) or 25
writer, stats, snaps, frame, n = None, [], [], first, 0
while True:
    out, g, inl, found = recognise(frame)
    stats.append((g, inl, found))
    n += 1
    if HEADLESS:
        if writer is None:
            writer = cv2.VideoWriter('L06-T04_output.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps, out.shape[1::-1])
        writer.write(out)
        if found and len(snaps) < 3 and (not snaps or n - snaps[-1][0] > 15):
            snaps.append((n, out))              # keep frames that show a detection
        if n >= MAX_FRAMES:
            break
    else:
        cv2.imshow('SIFT object recognition (q = quit)', out)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        if found and len(snaps) < 3 and (not snaps or n - snaps[-1][0] > 15):
            snaps.append((n, out))
    ok, frame = read(cap)
    if not ok:
        break
cap.release()
if writer is not None:
    writer.release()
if not HEADLESS:
    cv2.destroyAllWindows()

det = sum(s[2] for s in stats)
print(f'Frames processed: {n}; object found in {det} ({100 * det / max(n, 1):.0f}%)')
print(f'Mean good matches {np.mean([s[0] for s in stats]):.1f}, mean inliers {np.mean([s[1] for s in stats]):.1f}')
if snaps and snaps[-1][0] != n:
    snaps.append((n, out))
fig, axes = plt.subplots(1, len(snaps) + 1, figsize=(5 * (len(snaps) + 1), 4.5))
axes[0].imshow(cv2.cvtColor(ref, cv2.COLOR_BGR2RGB)); axes[0].set_title('Reference object')
for ax, (i, im) in zip(axes[1:], snaps):
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_title(f'Frame {i}')
for ax in axes:
    ax.axis('off')
plt.tight_layout()
plt.savefig('L06-T04_result.png', dpi=110, bbox_inches='tight')
plt.show()
