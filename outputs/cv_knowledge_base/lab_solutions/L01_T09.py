"""Lab 01 Task 9: Statistical Image Profiling with Pandas

Run: python L01_T09.py <image>      (needs: pip install pandas)

Approach:
1. Load the image and convert BGR -> RGB so the column names match the data.
2. Each channel is a 2D array (H x W); .flatten() turns it into a 1D array of H*W values.
3. pd.DataFrame({'Red': r, 'Green': g, 'Blue': b}) and .describe() give count, mean, std, min,
   quartiles and max per channel.

Observations:
- The channel with the highest mean dominates the colour of the image; a large std means a wide spread of
  brightness (high contrast) in that channel. The histogram figure shows the same distributions.
"""
import sys
import cv2
import matplotlib.pyplot as plt

try:
    import pandas as pd
except ImportError:
    print('This task needs pandas:  pip install pandas')
    sys.exit(2)

path = sys.argv[1] if len(sys.argv) > 1 else 'image.jpg'
img = cv2.imread(path)
if img is None:
    print(f'Error: could not load {path}')
    sys.exit(1)
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

red, green, blue = (rgb[:, :, i].flatten() for i in range(3))
df = pd.DataFrame({'Red': red, 'Green': green, 'Blue': blue})
summary = df.describe()
print(f'{len(df)} pixels ({img.shape[1]}x{img.shape[0]})')
print(summary.round(2))
print('\nMean / min / max / std per channel:')
print(df.agg(['mean', 'min', 'max', 'std']).round(2))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].imshow(rgb); axes[0].set_title('Image'); axes[0].axis('off')
for name, color in [('Red', 'red'), ('Green', 'green'), ('Blue', 'blue')]:
    axes[1].hist(df[name], bins=64, color=color, alpha=0.45, label=f'{name} (mean {df[name].mean():.0f})')
axes[1].set_title('Channel distributions'); axes[1].set_xlabel('value'); axes[1].legend()
plt.tight_layout()
plt.savefig('L01-T09_result.png', dpi=120, bbox_inches='tight')
plt.show()
