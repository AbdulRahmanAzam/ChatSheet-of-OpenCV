# Lab 06 – Wavelets, Boundary Detection, Hough Transform & SIFT

**Computer Vision (AI-4002) Lab** · National University of Computer & Emerging Sciences – NUCES Karachi · Department of Artificial Intelligence · Instructor: Talha Shahid

> Transcribed from `Lab 06 Manual.pdf` (posted on Classroom as "Lab Manual 06"; 24 pages, image-only PDF). The cover page of the PDF itself says "Lab 05". Figures are described in *[Figure: …]* notes.

## Contents

1. Objectives
2. Introduction to Wavelet Transformation
   - 2.1 Continuous Wavelet Transform (CWT)
   - 2.2 Discrete Wavelet Transform (DWT)
   - 2.3 Wavelet Packet Transform (WPT)
   - 2.4 Inverse Wavelet Transform
3. Boundary Detection
   - 3.1 Sobel Edge Detection
   - 3.2 Canny Edge Detection
   - 3.3 Laplacian of Gaussian (LoG)
4. Introduction to Hough Transformation
   - 4.1 Hough Transform for Line Detection
   - 4.2 Hough Transform for Circle Detection
5. SIFT Feature Extraction
   - 5.1 Scale-Space Extrema Detection
   - 5.2 Keypoint Localization
   - 5.3 Orientation Assignment
   - 5.4 Keypoint Descriptor Generation
   - 5.5 Keypoint Matching
   - 5.6 Outlier Rejection
   - 5.7 Final Matching and Homography Estimation

---

## 1. Objectives

1. Wavelet Transformation
2. Boundary Detection
3. Hough Transformation
4. Line Detection by Hough Transformation
5. SIFT Feature Extraction

## 2. Introduction to Wavelet Transformation

Wavelet transformation is a mathematical technique used in signal processing, data analysis, and image processing. It allows you to analyze a signal or image in terms of its frequency components at different scales. Wavelet transforms provide a time-frequency analysis that is particularly useful for non-stationary signals. There are several types of wavelet transforms, with the most common being the Continuous Wavelet Transform (CWT) and the Discrete Wavelet Transform (DWT).

### 2.1 Continuous Wavelet Transform (CWT)

**Mathematical Function:** The CWT involves continuous wavelet functions that are dilated and translated across the signal. The wavelet function, often denoted as ψ(t), is scaled by different frequencies and translated across time.

**Wavelet Families:** Different wavelet families can be used, such as the Morlet wavelet for analyzing oscillatory components in signals.

**Applications:** CWT is useful for analyzing time-frequency properties of continuous signals and is commonly used in applications like seismic signal analysis and image analysis.

### 2.2 Discrete Wavelet Transform (DWT)

**Mathematical Function:** The DWT involves discrete wavelet functions that are used to transform discrete signal data. The wavelet function is scaled and shifted across the signal in a discrete manner.

**Wavelet Families:** DWT uses various wavelet families, including Daubechies, Haar, and Symlet wavelets.

**Applications:** DWT is widely used in image compression, image denoising, and feature extraction. It's also used in signal compression and analysis.

### 2.3 Wavelet Packet Transform (WPT)

**Mathematical Function:** Wavelet packet transform is an extension of the DWT that allows for more flexible decomposition of signals. It decomposes signals into multiple subbands.

**Applications:** WPT can be used for analyzing signals with complex frequency content and for feature extraction in machine learning.

### 2.4 Inverse Wavelet Transform

**Mathematical Function:** To reconstruct a signal or image from its wavelet coefficients, an inverse wavelet transform is applied. It uses the original data along with the transformed coefficients to reconstruct the original signal.

**Applications:** Inverse wavelet transforms are crucial for signal and image reconstruction in applications like image compression and de-noising.

*[Figure: Three stacked plots of a stereo audio signal (≈175,000 samples, two channels in blue and orange) – "Original Audio" (amplitude −1 to 1), "Noisy Audio" (same signal with added noise), and "Cleaned Audio" (after wavelet denoising; amplitude about −0.5 to 0.5).]*

## 3. Boundary Detection

Boundary detection, often referred to as edge detection, is a fundamental concept in computer vision. It plays a crucial role in identifying the boundaries of objects within an image. These boundaries represent significant changes in intensity or color and are essential for various computer vision tasks, such as object recognition, image segmentation, and feature extraction.

Edges in an image are critical because they contain important information about the shapes and structures present. By detecting edges, computer vision algorithms can focus on these key regions, making it easier to analyze and interpret the content of an image.

*[Figure: "BOUNDARY DETECTION (EDGE DETECTION)" – Input: original scene (intensity & color) of a building and bicycle; Output: edge map (significant changes in intensity). "Isolating structural information to simplify image interpretation and feature extraction."]*

### 3.1 Sobel Edge Detection

Sobel edge detection is a basic gradient-based method. It applies convolution with two 3x3 kernels to calculate the gradient in the horizontal and vertical directions. The magnitude of the gradient represents the strength of the edge, and its direction indicates the edge's orientation.

*[Figure: "SOBEL EDGE DETECTION OPERATOR" – INPUT (a shaded cube) → CONVOLUTION KERNELS: Horizontal Gradient (Gx) kernel [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]] and Vertical Gradient (Gy) kernel [[-1, -2, -1], [0, 0, 0], [1, 2, 1]] → GRADIENT COMPONENTS: Gx output (highlighting vertical edges) and Gy output (highlighting horizontal edges) → FINAL MAGNITUDE $G=\sqrt{G_x^2+G_y^2}$ (final edge magnitude).]*

*[Figure: THE QUESTION – "Is the right brighter than the left? (Gx)" / "Is the bottom brighter than the top? (Gy)". THE KERNELS – Kx kernel [[-1, 0, +1], [-2, 0, 2], [-1, 0, +1]] = horizontal change (detects vertical edges); Ky kernel [[-1, -2, -1], [0, 0, 0], [+1, +2, +1]] = vertical change (detects horizontal edges); the centre ±2 is an "increased weight for robustness". THE MATH MADE VISUAL – Vertical edge patch [[10,10,10,200] ×3] gives a large Gx response (760): (1·200 + 2·200 + 1·200) − (1·10 + 2·10 + 1·10) = 800 − 40 = 760. Uniform area [[50,50,50] ×3] gives zero response (0): (1·50 + 2·50 + 1·50) − (1·50 + 2·50 + 1·50) = 200 − 200 = 0. "Sobel = A directional difference operation. It measures the intensity gradient to identify where boundaries occur."]*

*[Figure: "STEP 1: PREPARATION" – screenshots of code loading 'example.jpg' and converting it with `gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)`. "Computer vision tasks are often performed on grayscale images to simplify intensity analysis."]*

*[Figure: "STEP 2: DIRECTIONAL GRADIENTS" – `sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)`. "We use 64-bit floats (CV_64F) to preserve negative values, which indicate the direction of intensity change." The Gx and Gy kernels slide over the pixel grid (gray image) to give a gradient value (X-direction or Y-direction).]*

*[Figure: "STEP 3: GRADIENT MAGNITUDE" – "Combining directional changes gives us the total edge strength at every pixel." Gx² (horizontal change²) + Gy² (vertical change²) → √ → G (total gradient magnitude): **G = sqrt(Gx² + Gy²)**, `magnitude = np.sqrt(sobel_x**2 + sobel_y**2)`.]*

*[Figure: "STEP 4: OUTPUT" – "The final Edge Magnitude provides a clear map of all boundaries within the scene." Four panels of a tree in front of a building: Original, Sobel X, Sobel Y, Magnitude.]*

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image
image = cv2.imread("image.jpeg")

# Convert BGR to RGB for Matplotlib
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Sobel in X direction
sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)

# Sobel in Y direction
sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

# Calculate gradient magnitude
magnitude = np.sqrt(sobel_x**2 + sobel_y**2)

# Convert magnitude to uint8 for display
magnitude = np.uint8(np.clip(magnitude, 0, 255))

# Plot results
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(sobel_x, cmap="gray")
plt.title("Sobel X")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(sobel_y, cmap="gray")
plt.title("Sobel Y")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(magnitude, cmap="gray")
plt.title("Sobel Edge Magnitude")
plt.axis("off")

plt.tight_layout()
plt.show()
```

*[Output: 2×2 grid on the Frere Hall image – Original Image, Sobel X (embossed vertical edges on grey), Sobel Y (embossed horizontal edges on grey), Sobel Edge Magnitude (white edges on black).]*

### 3.2 Canny Edge Detection

Canny edge detection is a more sophisticated method that consists of multiple steps

- **Gaussian smoothing:** Reduces noise in the image.
- **Gradient calculation:** Calculates the gradient magnitude and direction.
- **Non-maximum suppression:** Eliminates weak edge pixels.
- **Hysteresis thresholding:** Tracks edges by linking strong edge pixels.

The Canny detector is known for its high accuracy and ability to detect thin and continuous edges.

*[Figure: Canny stages. **1. Gaussian Smoothing** – original image → smoothed image; "Reduces noise to prevent false edges." **2. Gradient Calculation** – "Finding edge magnitude and direction": horizontal gradient (Gx) and vertical gradient (Gy) from Sobel-like kernels → edge magnitude & direction. **3. Non-Maximum Suppression** – initial edges (magnitude) → local maximum check (e.g., along gradient direction) → thinned edges (1-pixel wide); "Thinning edges by keeping only the local maxima." **4. Hysteresis Thresholding** – "Final tracking by linking pixels between thresholds": above High Threshold (T_H) = strong edge, between Low Threshold (T_L) and T_H = weak edge, below = noise/non-edge; weak edges connected to strong edges are kept → final edge map.]*

*[Figure: "DEEP INTUITION OF CANNY EDGE DETECTION". **The Blur** (noise removal & preventing false edges): a noisy intensity transition is convolved with the Gaussian kernel [[1,2,1],[2,4,2],[1,2,1]]/16 to become a smooth, gradual ramp – prevents "false edges" from noise. **Thinning** (non-maximum suppression: thick to thin): find the peak gradient (local maximum) and suppress neighbours, e.g. 80 150 200 150 80 → 0 0 200 0 0 – a thick edge becomes a thin line. **Connectivity** (hysteresis & double thresholding): a strong pixel (200) above strong threshold T2 links weak pixels (100, 120, 180) above weak threshold T1 – "Weak pixels connected to Strong pixels are kept, bridging gaps"; an isolated weak pixel (110) is discarded. **Sobel vs Canny**: Sobel = intensity change detection (basic gradient calculation Gx, Gy; identifies sudden changes; susceptible to noise; thick edges). Canny = sophisticated boundary tracking pipeline (multi-stage: 1. noise reduction (Gaussian), 2. gradient calculation, 3. non-maximum suppression, 4. double thresholding, 5. hysteresis (edge tracking); robust, thin, connected edges).]*

```python
import cv2
import matplotlib.pyplot as plt

# Read image
image = cv2.imread("image.jpg")

# Convert BGR to RGB for Matplotlib
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Convert image to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Apply Gaussian Blur
blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)

# Apply Canny Edge Detection
edges = cv2.Canny(
    blurred,
    50,     # Lower threshold
    150     # Upper threshold
)

# Display results
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(gray, cmap="gray")
plt.title("Grayscale")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(blurred, cmap="gray")
plt.title("Gaussian Blurred")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(edges, cmap="gray")
plt.title("Canny Edges")
plt.axis("off")

plt.tight_layout()
plt.show()
```

*[Output: 2×2 grid – Original Image, Grayscale, Gaussian Blurred, Canny Edges (thin white edges on black).]*

### 3.3 Laplacian of Gaussian (LoG)

The LoG operator is used to detect edges by first applying a Gaussian smoothing filter to the image and then computing the Laplacian of the smoothed image. The zero-crossings of the resulting image indicate the edges. The LoG operator is effective at detecting edges with varying scales.

*[Figure: **The Signal** – First derivative (gradient): Canny/Sobel use the peak = edge strength; Second derivative (Laplacian): LoG uses the zero-crossing = edge location. **The Pipeline** – Canny: Gaussian Blur → Gradient → NMS (Non-Maximum Suppression) → Hysteresis (Thresholding) → Final Edges; LoG: Gaussian Blur → Laplacian → Zero-Crossing Detection → Final Edges. **The Intuition** – first derivative = speed ("How fast is intensity changing?"); second derivative = acceleration ("How quickly is the speed changing?").]*

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image
image = cv2.imread("image.jpg")

# Convert BGR to RGB for Matplotlib
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Step 1: Gaussian Blur
blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)

# Step 2: Apply Laplacian
laplacian = cv2.Laplacian(
    blurred,
    cv2.CV_64F
)

# Take absolute values for visualization
laplacian_abs = cv2.convertScaleAbs(laplacian)

# Display results
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(gray, cmap="gray")
plt.title("Grayscale")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(blurred, cmap="gray")
plt.title("Gaussian Blurred")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(laplacian_abs, cmap="gray")
plt.title("Laplacian of Gaussian (LoG)")
plt.axis("off")

plt.tight_layout()
plt.show()
```

*[Output: 2×2 grid – Original Image, Grayscale, Gaussian Blurred, Laplacian of Gaussian (LoG) (faint white edges on black).]*

## 4. Introduction to Hough Transformation

The Hough Transform is a fundamental technique in computer vision and image processing used to detect simple shapes within an image, most commonly lines and circles. It was first introduced by Paul Hough in 1962 for detecting lines in binary images, and later extended to detect other shapes like circles and ellipses. The Hough Transform is particularly useful when traditional methods like gradient-based edge detection are insufficient for detecting specific shapes. It's widely employed in various computer vision applications, such as image analysis, object recognition, and feature extraction.

The Hough Transform works by transforming the spatial domain of an image into a parameter space, where each pixel in the image corresponds to a curve or a point in this parameter space. The primary purpose of this transformation is to identify patterns that are represented as lines or curves in the parameter space.

### 4.1 Hough Transform for Line Detection

**Parametric Representation of Lines:** The Hough Transform starts with the parametric representation of lines, where a line in Cartesian coordinates (x, y) is represented as

$$y = mx + b$$

Here, 'm' is the slope of the line, and 'b' is the y-intercept

- **Parameter Space:** In the Hough Transform, we transform this representation into a parameter space with 'm' and 'b' as axes. Each line in the image corresponds to a point in this parameter space.
- **Voting:** For each edge pixel (typically obtained from edge detection methods like Canny), we calculate the 'm' and 'b' values that could generate the line passing through that pixel. This is essentially a voting process where we increment the corresponding (m, b) cell in the parameter space.
- **Peak Detection:** After processing all edge pixels, the parameter space is examined to find peaks. These peaks represent the lines in the image.
- **Back-Transformation:** Once the lines are detected in the parameter space, they can be back-transformed into the image space, revealing the position and orientation of the lines.

### 4.2 Hough Transform for Circle Detection

**Parametric Representation of Circles:** In the case of circle detection, a circle in Cartesian coordinates (x, y) is represented as

$$(x - a)^2 + (y - b)^2 = r^2$$

Here, (a, b) represents the center of the circle, and 'r' is its radius.

- **Parameter Space:** The parameter space for circle detection has three dimensions, corresponding to 'a,' 'b,' and 'r.'
- **Voting:** Similar to line detection, we vote for potential circle centers (a, b) and radii (r) based on edge pixel information in the image.
- **Peak Detection:** After processing all edge pixels, peaks in the parameter space correspond to potential circle centers and radii.
- **Back-Transformation:** Detected circles in the parameter space can be back-transformed into the image space, revealing the position and size of the circles.

## 5. SIFT Feature Extraction

SIFT (Scale-Invariant Feature Transform) is a powerful computer vision technique used for feature extraction and matching in images. It is particularly useful for tasks such as object recognition, image stitching, and tracking.

### 5.1 Scale-Space Extrema Detection

SIFT starts by detecting keypoint candidates at multiple scales within the image. This is achieved by applying a Difference of Gaussians (DoG) operator to identify local extrema in the scale space. The DoG is calculated by subtracting two Gaussian-blurred versions of the image.

*[Figure: "1. SCALE-SPACE EXTREMA DETECTION" – "Searching across multiple scales ensures we find features whether they are large or small." DoG = L(x, y, kσ) − L(x, y, σ). The original image L(x,y,σ₁) is blurred progressively into L(x,y,σ₂) … L(x,y,σ₅); adjacent levels are subtracted to give DoG Layer 1 (D₁ = σ₂ − σ₁), Layer 2 (D₂ = σ₃ − σ₂), Layer 3 (D₃ = σ₄ − σ₃), Layer 4 (D₄ = σ₅ − σ₄).]*

### 5.2 Keypoint Localization

For each candidate keypoint, SIFT refines the location by fitting a 3D quadratic function to the nearby data points in the scale space. This step helps to accurately localize the keypoints.

*[Figure: "2. KEYPOINT LOCALIZATION – Concept: The 26-Neighbor Check". "A keypoint must be a local maximum or minimum compared to its neighbors in space and scale." The keypoint candidate in the middle layer (scale σ) is compared with 8 neighbors in the same layer, 9 neighbors in the layer above (scale σ+1) and 9 in the layer below (scale σ−1): 8 + 9 + 9 = 26 neighbors. Objective: compare intensity with all 26 surrounding pixels to confirm a local extremum.]*

### 5.3 Orientation Assignment

To make the keypoints invariant to rotation, SIFT assigns an orientation to each keypoint based on the dominant gradient direction in its local neighborhood. This results in a canonical orientation for each keypoint.

*[Figure: "3. ORIENTATION ASSIGNMENT – Concept: 'Invariance to Rotation'". "Assigning a canonical orientation allows the descriptor to be relative, ensuring matches even if the image is rotated." Gradient arrows around a keypoint feed a polar orientation histogram (0°–360°); the dominant peak (angle ≈ 45°, magnitude high) gives the dominant orientation.]*

### 5.4 Keypoint Descriptor Generation

Around each keypoint, SIFT constructs a descriptor that characterizes the local image region. The descriptor is created by considering the gradient magnitudes and orientations in a specific pattern of sub-regions surrounding the keypoint. This pattern is divided into smaller bins, and histograms of gradient orientations are computed for each sub-region. The concatenated histograms form the keypoint descriptor.

*[Figure: "4. DESCRIPTOR GENERATION" – a 4×4 grid of cells around the keypoint, each with an 8-direction gradient histogram: **4 × 4 × 8 = 128 numbers**. "This 128-dimensional vector describes the local gradient structure, making it unique and robust to light changes."]*

### 5.5 Keypoint Matching

Once the descriptors are computed for keypoints in multiple images, these descriptors can be used to match keypoints between images. A common technique for matching involves calculating the Euclidean distance or other similarity measures between the descriptors of keypoints in different images.

### 5.6 Outlier Rejection

Keypoint matches may contain some outliers due to variations in lighting, viewpoint changes, or noise. Techniques like RANSAC (Random Sample Consensus) can be employed to robustly estimate transformation models (e.g., affine or perspective transformations) and reject outliers.

*[Figure: "5. MATCHING & OUTLIER REJECTION – Concept: Euclidean Distance + RANSAC". Lines connect keypoints between Image A and Image B; correct matches (inliers) are parallel, outliers are crossing lines. RANSAC filters the matches to keep only geometrically consistent matches. "Explanation: Descriptors are matched by similarity (e.g., Euclidean Distance), and RANSAC ensures only geometric consistent matches are kept."]*

### 5.7 Final Matching and Homography Estimation

After outlier rejection, the remaining keypoint matches are used to estimate the transformation (homography) between the images. This transformation can be used for image stitching, object recognition, or other applications.

```python
import cv2
import matplotlib.pyplot as plt

# Read image
image = cv2.imread("image.jpg")

# Convert BGR to RGB for Matplotlib
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Create SIFT detector
sift = cv2.SIFT_create()

# Detect keypoints and compute descriptors
keypoints, descriptors = sift.detectAndCompute(gray, None)

# Draw keypoints
image_keypoints = cv2.drawKeypoints(
    image_rgb,
    keypoints,
    None,
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
)

# Display
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(image_keypoints)
plt.title("SIFT Keypoints")
plt.axis("off")

plt.tight_layout()
plt.show()

# Print information
print("Number of keypoints:", len(keypoints))
print("Descriptor shape:", descriptors.shape)
```

*[Output: "Original Image" and "SIFT Keypoints" – the Frere Hall image with many small keypoint circles (rich keypoints show size and orientation).]*
