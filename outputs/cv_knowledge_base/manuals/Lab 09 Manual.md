# Lab 09 – Object Detection

**Computer Vision AI-4002** · Course Code: AI-4002 · Computer Vision Lab · Instructor: Talha Shahid

> Transcribed from `Lab 09 Manual.pdf` (posted on Classroom as `CV Lab-09.pdf`; 13 pages, image-only PDF). Figures are described in *[Figure: …]* notes.

## Table of Contents

1. Objectives
2. Object Detection and YOLO
   - 2.1 YOLO Versions Summary
3. YOLO Implementation
4. Alternative Object Detectors
   - 4.1 SSD (Single Shot MultiBox Detector)
   - 4.2 RetinaNet
5. Advanced Learning Techniques
   - 5.1 Zero-Shot Learning (ZSL)
   - 5.2 One-Shot Learning (OSL)
   - 5.3 Few-Shot Learning (FSL)
6. Pose Estimation
7. Lab Task

---

## 1. Objectives

1. Understand the working principles of one-stage object detectors.
2. Implement YOLO (You Only Look Once) using OpenCV and Ultralytics.
3. SSD (Single Shot MultiBox Detector).
4. RetinaNet.

## 2. Object Detection and YOLO

Object detection has become an increasingly popular field in computer vision, with YOLO (You Only Look Once) being one of the most widely used algorithms. We will explore how to use YOLO and a webcam to get started with a real-time object detection system.

YOLO was developed by Joseph Redmon and his team at the University of Washington and has become one of the most popular object detection algorithms used in computer vision applications. Unlike traditional object detection algorithms that require multiple passes over an image, YOLO processes the entire image in a single pass, making it much faster and more efficient.

YOLO has been used in a variety of applications, including self-driving cars, security systems, and image and video analysis. YOLO has been implemented in several deep learning frameworks, including Darknet, TensorFlow, and PyTorch. The original implementation of YOLO was done using the Darknet framework, which was developed by Joseph Redmon.

### 2.1 YOLO Versions Summary

| Version | Year | Framework/Technology | Backbone/Architecture | Key Improvements | Speed vs Accuracy | Remarks |
|---|---|---|---|---|---|---|
| YOLOv1 | 2016 | Darknet (C) | Custom CNN | First one-stage detector, predicts boxes + classes in one pass | Very fast, low accuracy | Introduced end-to-end object detection |
| YOLOv2 (YOLO9000) | 2017 | Darknet | Darknet-19 | Added BatchNorm, Anchor Boxes, and Multiscale Training | Faster and more accurate | Detected over 9000 object categories |
| YOLOv3 | 2018 | Darknet | Darknet-53 | Introduced residual connections and multi-scale prediction | Balanced accuracy and speed | Became standard in industry |
| YOLOv4 | 2020 | Darknet/OpenCV | CSPDarknet-53 | Mish activation, SPP, Mosaic Augmentation, CIoU loss | Faster and more robust | Optimized for GPU/CPU systems |
| YOLOv5 | 2020 | PyTorch (Ultralytics) | CSPNet | Auto-learning anchors, lightweight export (ONNX, CoreML, etc.) | Extremely fast, flexible | Community-driven evolution |
| YOLOv6 | 2022 | PyTorch | EfficientRep Backbone | Improved efficiency, distillation, quantization support | High speed, industrial grade | Developed for edge devices |
| YOLOv7 | 2022 | PyTorch | E-ELAN | Model re-parameterization, dynamic label assignment | Excellent accuracy/speed trade-off | Outperformed all previous versions |
| YOLOv8 | 2023 | Ultralytics | CSPDarknet + ConvNeXt | Unified detection, segmentation, pose estimation | High accuracy, easy API | Official Ultralytics release |
| YOLOv9 | 2024 | Ultralytics | GELAN + P2-P5 Path Aggregation | GELAN backbone, improved generalization, new loss | Improved small-object detection | Major architectural redesign |
| YOLOv10 | 2024 | Ultralytics | Unified Decoupled Head | Removed NMS (Non-Max Suppression), end-to-end training | Fastest version at launch | Highly optimized training/inference |
| YOLOv11 | 2024-2025 | Ultralytics | Advanced GELAN + CBNet backbone | Enhanced efficiency, Transformer attention integration, unified pipeline for detection/segmentation/pose | Best accuracy and speed so far | Latest release (Ultralytics 2025) |

**Summary**

- YOLOv1-v3 → Foundation and structural evolution (Darknet-based).
- YOLOv4-v7 → Accuracy and augmentation improvements (PyTorch migration).
- YOLOv8-v11 → Multi-task, transformer-enhanced, and hardware-optimized modern models (Ultralytics official line).

## 3. YOLO Implementation

1. We'll capture frames from the webcam using OpenCV. This can be done using the VideoCapture function in OpenCV.
2. ```python
   import cv2

   cap = cv2.VideoCapture(0)
   cap.set(3, 640)
   cap.set(4, 480)

   while True:
       ret, img = cap.read()
       cv2.imshow('Webcam', img)
       if cv2.waitKey(1) == ord('q'):
           break

   cap.release()
   cv2.destroyAllWindows()
   ```
3. We install the ultralytics library that makes working with YOLO very easy and hassle-free.

   ```
   pip install ultralytics
   ```
4. The YOLO model is loaded using the ultralytics library and specifies the location of the YOLO weights file in the yolo-Weights/yolov8n.pt.

   ```python
   from ultralytics import YOLO

   model = YOLO("yolo-Weights/yolov8n.pt")
   ```
5. We instantiate a classNames variable containing a list of object classes that the YOLO model is trained to detect.

   ```python
   classNames = [
       "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
       "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
       "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
       "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
       "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
       "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
       "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
       "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
       "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
       "teddy bear", "hair drier", "toothbrush"
   ]
   ```

   *(The manual's step numbers repeat (2, 3, 3, 4, 5); they are renumbered here.)*

6. The while loop starts and it reads each frame from the webcam using cap.read(). Then it passes the frame to the YOLO model for object detection. The results of object detection are stored in the 'results' variable.

```python
import math
import cv2

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

while True:
    success, img = cap.read()
    results = model(img, stream=True)

    # coordinates
    for r in results:
        boxes = r.boxes
        for box in boxes:
            # bounding box
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)  # convert to int values
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 3)

            # confidence
            confidence = math.ceil((box.conf[0] * 100)) / 100
            print("Confidence-->", confidence)

            # class name
            cls = int(box.cls[0])
            print("Class name -->", classNames[cls])

            # object details
            org = [x1, y1]
            font = cv2.FONT_HERSHEY_SIMPLEX
            fontScale = 1
            color = (255, 0, 0)
            thickness = 2
            cv2.putText(img, classNames[cls], org, font, fontScale, color, thickness)

    cv2.imshow('Webcam', img)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

> **Task 1:** Car detection on custom street dataset (Available in Google Colab)
>
> **Task 2:** Multi-class safety monitor (person, bike, helmet) + helmet compliance logic

## 4. Alternative Object Detectors

### 4.1 SSD (Single Shot MultiBox Detector)

**Definition**

SSD is a one-stage object detector that predicts bounding boxes and class probabilities from multiple feature maps of different resolutions all in a single forward pass.

**Description**

- Uses VGG16 or MobileNet backbone.
- Employs default boxes (anchors) at each feature map location.
- Fast and efficient for real-time use.

```python
import cv2
import tensorflow as tf

# Load pre-trained SSD model from TensorFlow Hub
detector = tf.saved_model.load("ssd_mobilenet_v2_fpnlite_320x320/saved_model")
img = cv2.imread("test.jpg")
input_tensor = tf.convert_to_tensor([img])
detections = detector(input_tensor)
print(detections['detection_classes'])
```

### 4.2 RetinaNet

**Definition**

RetinaNet is a one-stage detector developed by Facebook AI Research (FAIR) in 2017 that uses Focal Loss to handle the problem of class imbalance between background and object classes.

**Description**

- Uses ResNet + FPN (Feature Pyramid Network) as backbone.
- Introduced Focal Loss to focus training on hard, misclassified examples.
- Provides accuracy close to two-stage detectors (like Faster R-CNN) while being faster.

```python
import torch
from torchvision.models.detection import retinanet_resnet50_fpn

# Load RetinaNet pre-trained model
model = retinanet_resnet50_fpn(pretrained=True)
model.eval()
print("RetinaNet model loaded successfully!")
```

*(Newer torchvision versions replace `pretrained=True` with `weights="DEFAULT"`.)*

## 5. Advanced Learning Techniques

### 5.1 Zero-Shot Learning (ZSL)

Zero-Shot Learning allows a model to recognize and classify objects/classes it has never seen during training using semantic information or attributes.

- No training samples for the new class.
- Model relies on semantic descriptions, embeddings, or attributes to detect/classify.
- Commonly used in object detection, NLP, and image generation.

**Example**

Train: (dog, cat, horse)
Test: (zebra) → Model recognizes zebra based on semantic attributes (e.g., stripes, four legs).

```python
from ultralytics import YOLO

# Load pretrained YOLOv8 model
model = YOLO("yolov8n.pt")
# Zero-Shot detection using class names not in training
results = model.predict(source="test_images/", classes=[0, 1, 2], names=["dog", "cat", "zebra"], show=True)
```

*(Note: plain YOLOv8 has no `names=` argument for `predict` and cannot detect unseen classes; real zero-shot detection with Ultralytics uses YOLO-World, e.g. `YOLO("yolov8s-world.pt")` followed by `model.set_classes(["dog", "cat", "zebra"])`.)*

### 5.2 One-Shot Learning (OSL)

One-Shot Learning allows the model to learn from only one example per class and generalize to new images of that class.

**Explanation**

- Useful when data is extremely limited.
- Typically uses Siamese networks or metric learning to compare similarity between images rather than directly predicting labels.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# Define a simple Siamese network
class SiameseNet(nn.Module):
    def __init__(self):
        super(SiameseNet, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(32 * 6 * 6, 128), nn.ReLU(), nn.Linear(128, 64)
        )

    def forward_one(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

    def forward(self, input1, input2):
        out1 = self.forward_one(input1)
        out2 = self.forward_one(input2)
        return out1, out2

# Contrastive Loss example
def contrastive_loss(out1, out2, label, margin=1.0):
    dist = F.pairwise_distance(out1, out2)
    loss = (1 - label) * torch.pow(dist, 2) + label * torch.pow(torch.clamp(margin - dist, min=0.0), 2)
    return loss.mean()
```

### 5.3 Few-Shot Learning (FSL)

**Definition**

Few-Shot Learning allows the model to learn from a small number of examples (2-50 per class) and generalize to new examples.

**Explanation**

- Combines transfer learning or meta-learning to learn a representation that works on unseen classes.
- Often uses prototypical networks or MAML.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# Compute prototype for each class
def compute_prototypes(features, labels):
    classes = torch.unique(labels)
    prototypes = []
    for cls in classes:
        cls_feats = features[labels == cls]
        prototype = cls_feats.mean(dim=0)
        prototypes.append(prototype)
    return torch.stack(prototypes)

# Example similarity measure
def classify_query(query_feat, prototypes):
    # cosine similarity
    sims = F.cosine_similarity(query_feat.unsqueeze(0), prototypes)
    pred_class = sims.argmax()
    return pred_class
```

## 6. Pose Estimation

**Definition**

Pose Estimation is the task of detecting key points (joints) of humans or objects in an image or video.

**Explanation**

- Can be 2D (image plane) or 3D (space).
- Outputs coordinates of body parts (head, shoulders, elbows, knees, feet).
- Often uses CNNs, OpenPose, MediaPipe, HRNet.

**Use Cases:**

- Fitness tracking (counting exercises)
- Gesture recognition
- Sports analytics

```python
import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True)
mp_drawing = mp.solutions.drawing_utils

# Read image
image = cv2.imread("person.jpg")
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Pose detection
results = pose.process(image_rgb)

# Draw keypoints
if results.pose_landmarks:
    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

# Show
cv2.imshow("Pose Estimation", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

## 7. Lab Task

1. Use YOLO any version using live web camera detect your lab assets.
2. Implement and Run:
   - Implement YOLOv3, SSD, and RetinaNet on a common image or video dataset (or webcam feed).
   - Use pre-trained models available in OpenCV, TensorFlow, or PyTorch.
   - Display bounding boxes, class labels, and confidence scores for detected objects.
3. Measure & Record:
   - Detection Speed (FPS) for each model.
   - Accuracy / Confidence Scores on different object types.
   - Model size and inference time per frame.
4. Discuss which model performs best for:
   - Real-time detection
   - Small object recognition
   - Resource-limited systems (e.g., CPU-only)
5. Real-Time Pose Estimation from Webcam

   **Objective:** Detect human pose in real-time from webcam feed.

   **Steps:**

   a. Access webcam using OpenCV.
   b. Apply pose estimation frame by frame.
   c. Draw skeletons and update in real-time.
   d. Optional: Show angles between joints (e.g., elbow angle).

   **Expected Output:**

   - Live video feed with human skeleton overlay.
   - Real-time coordinates update.
