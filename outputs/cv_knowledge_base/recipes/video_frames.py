"""Read a video frame by frame, save every Nth frame and write a processed video

Asks: read a video and save every 10th frame; extract frames from a video; write a video with videowriter; process webcam frames
Run: python video_frames.py <video file or 0> [N]

How it works: cv2.VideoCapture(path or camera index) -> cap.read() returns (ok, frame) until the end;
CAP_PROP_FPS / FRAME_COUNT / FRAME_WIDTH give the video's properties. cv2.VideoWriter(name, fourcc, fps,
(w, h)) writes frames of exactly that size (mp4v for .mp4, XVID for .avi; isColor=False for gray frames).
Always cap.release() and writer.release(), or the file stays incomplete.
"""
import os
import sys
import cv2

source = sys.argv[1] if len(sys.argv) > 1 else '0'
N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
MAX_FRAMES = 300
cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
if not cap.isOpened():
    print(f'Error: could not open {source}')
    sys.exit(1)
fps = cap.get(cv2.CAP_PROP_FPS) or 25
w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f'{w}x{h} at {fps:.1f} fps, {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))} frames')
os.makedirs('frames', exist_ok=True)
writer = cv2.VideoWriter('edges.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h), isColor=False)
i = saved = 0
while i < MAX_FRAMES:
    ok, frame = cap.read()
    if not ok:
        break
    if i % N == 0:
        cv2.imwrite(f'frames/frame_{i:05d}.jpg', frame)
        saved += 1
    writer.write(cv2.Canny(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 80, 160))     # any per-frame processing
    i += 1
cap.release()
writer.release()
print(f'read {i} frames, saved {saved} to frames/, wrote edges.mp4')
