"""Human pose estimation on one image: keypoints and skeleton

Asks: pose estimation on an image; detect human body keypoints and draw skeleton; mediapipe pose image
Run: python pose_image.py <photo of a person>       pip install mediapipe   (or: pip install ultralytics)

How it works: the model returns body landmarks (MediaPipe: 33 points with x, y in 0..1 and a visibility;
YOLOv8-pose: 17 COCO keypoints in pixels) and the skeleton connects them. MediaPipe's classic API
(mp.solutions.pose, as in the Lab 09 manual) is missing in new MediaPipe releases; then the script uses
YOLOv8-pose instead.
"""
import sys
import cv2

path = sys.argv[1] if len(sys.argv) > 1 else 'person.jpg'
image = cv2.imread(path)
if image is None:
    print(f'Error: could not load {path}')
    sys.exit(1)

try:
    import mediapipe as mp
    mp_pose = mp.solutions.pose
except (ImportError, AttributeError):
    mp_pose = None

if mp_pose is not None:
    with mp_pose.Pose(static_image_mode=True) as pose:
        results = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if results.pose_landmarks:
        mp.solutions.drawing_utils.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        h, w = image.shape[:2]
        for name in ('NOSE', 'LEFT_WRIST', 'RIGHT_WRIST'):
            lm = results.pose_landmarks.landmark[mp_pose.PoseLandmark[name]]
            print(f'{name:12s} ({lm.x * w:.0f}, {lm.y * h:.0f})  visibility {lm.visibility:.2f}')
    else:
        print('No person found')
else:
    try:
        from ultralytics import YOLO
    except ImportError:
        print('pip install mediapipe   (or pip install ultralytics)')
        sys.exit(2)
    r = YOLO('yolov8n-pose.pt')(image, verbose=False)[0]
    image = r.plot()
    k = r.keypoints.xy.cpu().numpy()
    print(f'{len(k)} person(s); first person keypoints (x, y):')
    for name, i in (('nose', 0), ('left_wrist', 9), ('right_wrist', 10)):
        if len(k):
            print(f'  {name:12s} ({k[0][i][0]:.0f}, {k[0][i][1]:.0f})')
cv2.imwrite('pose_result.jpg', image)
