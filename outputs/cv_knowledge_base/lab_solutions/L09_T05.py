"""Lab 09 Task 5: Real-Time Pose Estimation from a Webcam

Run: python L09_T05.py [source]      (0 = webcam (default), a video file, or one image)
     pip install mediapipe opencv-python      (fallback: pip install ultralytics)

Approach:
a. Access the webcam with cv2.VideoCapture(0).
b. Pose estimation frame by frame with MediaPipe Pose (mp.solutions.pose, as in the Lab 09 manual;
   static_image_mode=False so it tracks between frames). Newer MediaPipe builds without mp.solutions
   fall back to the ultralytics YOLOv8-pose model (same 17 COCO keypoints idea).
c. Draw the skeleton (landmarks + connections) on every frame; the window updates in real time.
d. Joint angles: the elbow angle is the angle at the elbow between the upper arm (elbow->shoulder) and
   the forearm (elbow->wrist): angle = arccos(u.v / (|u| |v|)); left and right elbows are shown next to
   the joints. The pixel coordinates of the wrists and the FPS are written on the frame and printed
   (real-time coordinate update).
Headless (CVASSIST_HEADLESS=1) or a file source: at most MAX_FRAMES frames, saved to L09-T05_output.mp4
and L09-T05_result.png.

Observations:
- Landmarks are found reliably for a full, well-lit person facing the camera; occluded or out-of-frame
  joints get low visibility and jump around (VIS_MIN hides them).
"""
import os
import sys
import time
import cv2
import numpy as np

MAX_FRAMES = 150
VIS_MIN = 0.5
HEADLESS = os.environ.get('CVASSIST_HEADLESS') == '1'
IMAGE_EXT = ('.jpg', '.jpeg', '.png', '.bmp')

try:
    import mediapipe as mp
    mp_pose = mp.solutions.pose
    BACKEND = 'mediapipe'
except (ImportError, AttributeError):
    try:
        from ultralytics import YOLO
        BACKEND = 'yolo'
    except ImportError:
        print('This task needs MediaPipe: pip install mediapipe   (or: pip install ultralytics)')
        sys.exit(2)


def angle(a, b, c):
    """Angle at b (degrees) between b->a and b->c."""
    u, v = np.array(a, float) - b, np.array(c, float) - b
    return float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9), -1, 1))))


class Estimator:
    """Returns named keypoints {name: (x, y)} in pixels and draws the skeleton."""
    def __init__(self, static):
        if BACKEND == 'mediapipe':
            self.pose = mp_pose.Pose(static_image_mode=static, min_detection_confidence=0.5, min_tracking_confidence=0.5)
            self.draw = mp.solutions.drawing_utils
        else:
            self.model = YOLO('yolov8n-pose.pt')

    def __call__(self, frame):
        h, w = frame.shape[:2]
        pts = {}
        if BACKEND == 'mediapipe':
            res = self.pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_landmarks:
                self.draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                L = mp_pose.PoseLandmark
                for side in ('LEFT', 'RIGHT'):
                    for j in ('SHOULDER', 'ELBOW', 'WRIST'):
                        lm = res.pose_landmarks.landmark[L[f'{side}_{j}']]
                        if lm.visibility >= VIS_MIN:
                            pts[f'{side.lower()}_{j.lower()}'] = (lm.x * w, lm.y * h)
            return pts, 1 if res.pose_landmarks else 0
        r = self.model(frame, verbose=False)[0]
        frame[:] = r.plot(boxes=False)
        if r.keypoints is None or len(r.keypoints) == 0:
            return pts, 0
        k = r.keypoints.xy[0].cpu().numpy()
        conf = r.keypoints.conf[0].cpu().numpy() if r.keypoints.conf is not None else np.ones(len(k))
        idx = {'left_shoulder': 5, 'right_shoulder': 6, 'left_elbow': 7, 'right_elbow': 8, 'left_wrist': 9, 'right_wrist': 10}
        for name, i in idx.items():
            if conf[i] >= VIS_MIN:
                pts[name] = tuple(k[i])
        return pts, len(r.keypoints)


def annotate(frame, pts, fps):
    info = []
    for side in ('left', 'right'):
        s, e, wr = (pts.get(f'{side}_{j}') for j in ('shoulder', 'elbow', 'wrist'))
        if s and e and wr:
            a = angle(s, np.array(e), wr)
            cv2.putText(frame, f'{a:.0f} deg', (int(e[0]) + 8, int(e[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            info.append(f'{side} elbow {a:.0f} deg')
        if wr:
            info.append(f'{side} wrist ({wr[0]:.0f}, {wr[1]:.0f})')
    cv2.putText(frame, f'FPS {fps:.1f}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    for i, t in enumerate(info):
        cv2.putText(frame, t, (10, 60 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)
    return info


source = sys.argv[1] if len(sys.argv) > 1 else '0'
print(f'Pose backend: {BACKEND}')
if source.lower().endswith(IMAGE_EXT):
    frame = cv2.imread(source)
    if frame is None:
        print(f'Error: could not load {source}')
        sys.exit(1)
    est = Estimator(static=True)
    t = time.time()
    pts, people = est(frame)
    info = annotate(frame, pts, 1 / max(time.time() - t, 1e-6))
    print(f'People with a skeleton: {people}; ' + ('; '.join(info) if info else 'arm joints not visible'))
    cv2.imwrite('L09-T05_result.png', frame)
    sys.exit(0)

cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
if not cap.isOpened():
    print(f'Error: could not open video source {source}')
    sys.exit(1)
est = Estimator(static=False)
file_mode = HEADLESS or not source.isdigit()
writer, n, t0, last, detected = None, 0, time.time(), None, 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    pts, people = est(frame)
    n += 1
    detected += people > 0
    info = annotate(frame, pts, n / (time.time() - t0))
    if n % 15 == 0:
        print(f'frame {n}: ' + ('; '.join(info) if info else 'no arm joints'))
    last = frame
    if file_mode:
        if writer is None:
            writer = cv2.VideoWriter('L09-T05_output.mp4', cv2.VideoWriter_fourcc(*'mp4v'), cap.get(cv2.CAP_PROP_FPS) or 25,
                                     frame.shape[1::-1])
        writer.write(frame)
        if HEADLESS and n >= MAX_FRAMES:
            break
    if not HEADLESS:
        cv2.imshow('Pose estimation (q = quit)', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
cap.release()
if writer is not None:
    writer.release()
if not HEADLESS:
    cv2.destroyAllWindows()
if last is None:
    print('Error: no frames read')
    sys.exit(1)
print(f'Frames {n}, skeleton found in {detected}, average {n / (time.time() - t0):.1f} FPS')
cv2.imwrite('L09-T05_result.png', last)
