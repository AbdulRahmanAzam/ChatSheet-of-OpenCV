"""Lab 02 Task 1: Diagnostic Enhancement of Chest X-Rays

Run: python L02_T01.py <chest x-ray image>

Approach:
1. Load the X-ray as one grayscale (single-channel) matrix.
2. Histogram equalization (cv2.equalizeHist) spreads the crowded dark intensities over 0-255.
3. COLORMAP_JET maps intensity to colour (blue = low, red = high) on the equalized image.
4. Colour balance: gray-world correction scales B, G, R so their means become equal, removing the cast
   the colour map introduces.
5. Strict threshold (THRESH = 200 on the equalized image) keeps only the densest tissue (bone, dense fluid).
6. Log transform s = c*log(1 + r), c = 255/log(256), applied to the RAW image: expands dark values.
7. Power law s = 255*(r/255)^gamma with gamma = 0.6 < 1 brightens midtones and softens bone contrast.

Answers:
- Equalization: the raw X-ray uses only a narrow band of dark values; equalization redistributes them so
  lung fields, vessels and rib edges become visible.
- Colour mapping: the eye separates hues far better than ~50 gray levels, so small intensity differences
  (e.g. fluid boundaries) become different colours.
- Log transform: its steep slope near 0 stretches the darkest values the most, revealing the faint outer
  ribcage in an underexposed film; bright values are compressed.
- Gamma < 1: lifts midtones (soft lung tissue) while compressing the brightest bone values, so harsh bone
  contrast is reduced.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

THRESH = 200          # densest-tissue threshold on the equalized image (raise = only bone)
GAMMA = 0.6           # < 1 brightens midtones


def gray_world(bgr):
    """Scale each channel so all three have the same mean (neutralises a colour cast)."""
    f = bgr.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)
    gains = means.mean() / np.maximum(means, 1e-6)
    return np.clip(f * gains, 0, 255).astype(np.uint8), gains


path = sys.argv[1] if len(sys.argv) > 1 else 'data/sample_xray.png'
xray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
if xray is None:
    print(f'Error: could not load {path}')
    sys.exit(1)

equalized = cv2.equalizeHist(xray)
heatmap = cv2.applyColorMap(equalized, cv2.COLORMAP_JET)
balanced, gains = gray_world(heatmap)
_, dense = cv2.threshold(equalized, THRESH, 255, cv2.THRESH_BINARY)
c = 255 / np.log(256)
log_img = np.uint8(np.clip(c * np.log1p(xray.astype(np.float32)), 0, 255))
gamma_img = np.uint8(np.clip(255 * (xray / 255.0) ** GAMMA, 0, 255))

print(f'Raw mean {xray.mean():.1f}, std {xray.std():.1f}  ->  equalized mean {equalized.mean():.1f}, std {equalized.std():.1f}')
print(f'Gray-world gains (B, G, R): {np.round(gains, 3)}')
print(f'Dense tissue (> {THRESH}): {100 * (dense > 0).mean():.1f}% of pixels')
print(f'Log: mean {xray.mean():.1f} -> {log_img.mean():.1f};  gamma {GAMMA}: mean -> {gamma_img.mean():.1f}')

panels = [(xray, 'Raw X-ray'), (equalized, 'Histogram equalized'), (heatmap, 'COLORMAP_JET'),
          (balanced, 'Colour balanced (gray world)'), (dense, f'Dense tissue (> {THRESH})'),
          (log_img, 'Log transform (raw)'), (gamma_img, f'Power law gamma={GAMMA}')]
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
for ax, (im, t) in zip(axes.flat, panels):
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im.ndim == 3 else im, cmap='gray', vmin=0, vmax=255)
    ax.set_title(t, fontsize=12)
axes.flat[7].hist(xray.ravel(), 64, color='gray', alpha=0.6, label='raw')
axes.flat[7].hist(equalized.ravel(), 64, color='teal', alpha=0.5, label='equalized')
axes.flat[7].set_title('Histograms'); axes.flat[7].legend()
for ax in list(axes.flat)[:7]:
    ax.axis('off')
plt.tight_layout()
plt.savefig('L02-T01_result.png', dpi=110, bbox_inches='tight')
plt.show()
