"""Real-time pose estimation from a webcam with skeleton overlay

Asks: real time pose estimation webcam; live skeleton from camera; pose detection video frames
Run: python pose_webcam.py [source]    (0 = webcam, or a video file; q quits)   pip install mediapipe (or ultralytics)

How it works: each frame -> pose model -> landmarks drawn as a skeleton; static_image_mode=False lets
MediaPipe track the person between frames (faster and steadier). Falls back to YOLOv8-pose when the classic
MediaPipe API is missing. For joint angles see `cvassist ask "elbow angle from pose landmarks"`; the full
lab version with angles and coordinates is `cvassist lab L09-T05`.
"""
import os
import sys
import cv2

HEADLESS = os.environ.get('CVASSIST_HEADLESS') == '1'
try:
    import mediapipe as mp
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=False)
    yolo = None
except (ImportError, AttributeError):
    try:
        from ultralytics import YOLO
    except ImportError:
        print('pip install mediapipe   (or pip install ultralytics)')
        sys.exit(2)
    yolo = YOLO('yolov8n-pose.pt')

source = sys.argv[1] if len(sys.argv) > 1 else '0'
cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
if not cap.isOpened():
    print(f'Error: could not open {source}')
    sys.exit(1)
n, last = 0, None
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if yolo is None:
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_landmarks:
            mp.solutions.drawing_utils.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)
    else:
        frame = yolo(frame, verbose=False)[0].plot(boxes=False)
    n += 1
    last = frame
    if HEADLESS:
        if n >= 60:
            break
        continue
    cv2.imshow('Pose', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
if not HEADLESS:
    cv2.destroyAllWindows()
print(f'{n} frames processed')
if last is not None:
    cv2.imwrite('pose_webcam_last.jpg', last)
