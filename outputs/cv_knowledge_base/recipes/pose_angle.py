"""Joint angle from three pose keypoints (elbow, knee, ...)

Asks: calculate elbow angle from pose landmarks; angle at the knee from three keypoints; joint angle between keypoints
Run: python pose_angle.py

How it works: for joint B with neighbours A and C (elbow: A = shoulder, B = elbow, C = wrist; knee: hip,
knee, ankle) the angle is between vectors BA and BC: angle = arccos(BA.BC / (|BA| |BC|)), in degrees.
180 = straight limb. Use pixel coordinates (MediaPipe gives 0..1: multiply x by width, y by height first,
otherwise a non-square image distorts the angle).
"""
import numpy as np


def joint_angle(a, b, c):
    """Angle at b in degrees, for 2D or 3D points a, b, c."""
    ba, bc = np.asarray(a, float) - b, np.asarray(c, float) - b
    cos = ba @ bc / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


shoulder, elbow, wrist = (300, 200), (360, 300), (460, 300)
print(f'elbow angle: {joint_angle(shoulder, np.array(elbow), wrist):.1f} deg')       # 121.0
hip, knee, ankle = (400, 500), (400, 650), (400, 800)
print(f'knee angle:  {joint_angle(hip, np.array(knee), ankle):.1f} deg (straight leg)')  # 180.0
# With MediaPipe: lm = results.pose_landmarks.landmark
#   p = lambda i: (lm[i].x * w, lm[i].y * h);  joint_angle(p(11), np.array(p(13)), p(15))   # left elbow
# With YOLOv8-pose (COCO order): k = r.keypoints.xy[0];  joint_angle(k[5], k[7], k[9])     # left elbow
