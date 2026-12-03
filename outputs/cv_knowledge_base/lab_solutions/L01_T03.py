"""Lab 01 Task 3: Safe Image Loading & RGB Visualization

Run: python L01_T03.py <image>

Approach:
1. cv2.imread(image_path) returns None (it does not raise an error) when the path is wrong, so check
   `if image is None:` and print "Error: Image not found." before doing anything else.
2. OpenCV stores colour images as BGR; Matplotlib expects RGB, so convert with cv2.COLOR_BGR2RGB
   (without it red and blue are swapped and skin looks blue).
3. plt.figure(figsize=(8, 6)), plt.axis('off'), plt.imshow, a formatted title, plt.show().

Observations:
- The left panel of the saved figure shows the raw BGR array drawn as if it were RGB (wrong colours);
  the right panel is the converted image with the formatted title.
"""
import sys
import cv2
import matplotlib.pyplot as plt

image_path = sys.argv[1] if len(sys.argv) > 1 else 'Sukuna.jpeg'
image = cv2.imread(image_path)
if image is None:
    print(f'Error: Image not found. ({image_path})')
    sys.exit(1)

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
print(f'Loaded {image_path}: {image.shape[1]}x{image.shape[0]} pixels, {image.shape[2]} channels')

# Side-by-side comparison (all Lab 01 visualisations use subplots)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].imshow(image)                        # BGR shown as RGB: wrong colours
axes[0].set_title('Without conversion (BGR shown as RGB)', fontsize=12)
axes[1].imshow(image_rgb)
axes[1].set_title('Converted to RGB', fontsize=12)
for ax in axes:
    ax.axis('off')
plt.tight_layout()
plt.savefig('L01-T03_comparison.png', dpi=120, bbox_inches='tight')

# The figure the task asks for
plt.figure(figsize=(8, 6))
plt.imshow(image_rgb)
plt.axis('off')
plt.title('King of Curses - Ryomen Sukuna', fontsize=16, color='darkred', pad=15, fontweight='bold')
plt.savefig('L01-T03_result.png', dpi=120, bbox_inches='tight')
plt.show()
