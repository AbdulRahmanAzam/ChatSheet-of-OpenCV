"""Lab 02 Task 2: Multi-modal Cardiac Image Fusion

Run: python L02_T02.py <ct slice> <mri slice>

Approach:
1. Load the CT and MRI slices in grayscale. The task gives perfectly aligned (registered) slices; if their
   sizes differ the MRI is resized to the CT size (resizing is NOT registration, it only matches shapes).
2. Equalize each modality independently (cv2.equalizeHist) so both use the full 0-255 range.
3. Colour maps: CT -> COLORMAP_BONE (structure), MRI -> COLORMAP_JET (tissue variation).
4. Weighted fusion: cv2.addWeighted(ct_color, ALPHA, mri_color, 1 - ALPHA, 0) with ALPHA = 0.7 on CT.
5. Log and power-law (gamma 0.8) on the fused image keep detail out of pure black / pure white.
6. CT, MRI and fused output side by side; contrast (std) and edge strength printed for comparison.

Answers:
- Why weight CT more: CT preserves sharp anatomical (bone, wall) edges; a 0.7/0.3 split keeps those edges
  while the MRI colour still shows soft-tissue variation inside.
- Why log / gamma after fusion: adding two images can push values into saturation or crush dark ones;
  log expands dark values and gamma < 1 lifts midtones, so less information is lost at either end.
- Validation: the fused image should keep the CT's edge strength (Sobel mean) close to the CT alone, and
  show more intensity variation inside soft tissue than the CT alone.
"""
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

ALPHA = 0.7       # CT weight (MRI weight = 1 - ALPHA)
GAMMA = 0.8


def edge_strength(img):
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(np.mean(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))))


ct_path = sys.argv[1] if len(sys.argv) > 1 else 'data/ct.png'
mri_path = sys.argv[2] if len(sys.argv) > 2 else 'data/mri.png'
ct = cv2.imread(ct_path, cv2.IMREAD_GRAYSCALE)
mri = cv2.imread(mri_path, cv2.IMREAD_GRAYSCALE)
for p, im in [(ct_path, ct), (mri_path, mri)]:
    if im is None:
        print(f'Error: could not load {p}')
        sys.exit(1)
if mri.shape != ct.shape:
    print(f'Note: MRI {mri.shape[::-1]} resized to CT {ct.shape[::-1]} (shape match only, not registration)')
    mri = cv2.resize(mri, ct.shape[::-1], interpolation=cv2.INTER_AREA)

ct_eq, mri_eq = cv2.equalizeHist(ct), cv2.equalizeHist(mri)
ct_color = cv2.applyColorMap(ct_eq, cv2.COLORMAP_BONE)
mri_color = cv2.applyColorMap(mri_eq, cv2.COLORMAP_JET)
fused = cv2.addWeighted(ct_color, ALPHA, mri_color, 1 - ALPHA, 0)

f = fused.astype(np.float32)
fused_log = np.uint8(np.clip(255 / np.log(256) * np.log1p(f), 0, 255))
fused_gamma = np.uint8(np.clip(255 * (f / 255) ** GAMMA, 0, 255))

print(f'Weights: CT {ALPHA}, MRI {1 - ALPHA:.1f}')
print(f'{"image":<16}{"mean":>8}{"std":>8}{"edge":>8}{"black%":>8}{"white%":>8}')
for name, im in [('CT', ct), ('MRI', mri), ('fused', fused), ('fused log', fused_log), ('fused gamma', fused_gamma)]:
    g = im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    print(f'{name:<16}{g.mean():8.1f}{g.std():8.1f}{edge_strength(im):8.1f}{100 * (g < 5).mean():8.1f}{100 * (g > 250).mean():8.1f}')

panels = [(ct, 'CT slice'), (mri, 'MRI slice'), (ct_color, 'CT equalized, BONE'), (mri_color, 'MRI equalized, JET'),
          (fused, f'Fused (CT {ALPHA} / MRI {1 - ALPHA:.1f})'), (fused_log, 'Fused + log'), (fused_gamma, f'Fused + gamma {GAMMA}')]
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
for ax, (im, t) in zip(axes.flat, panels):
    ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im.ndim == 3 else im, cmap='gray')
    ax.set_title(t, fontsize=12)
for ax in axes.flat:
    ax.axis('off')
plt.tight_layout()
plt.savefig('L02-T02_result.png', dpi=110, bbox_inches='tight')
plt.show()
