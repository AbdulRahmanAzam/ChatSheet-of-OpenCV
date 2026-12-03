"""Haar wavelet decomposition and soft-threshold denoising of a 1D signal

Asks: denoise a 1d signal with haar wavelet; wavelet decomposition soft thresholding; pywt wavedec waverec
Run: python wavelet_denoise.py

How it works: one Haar level splits a signal into approximation a = (x[2i] + x[2i+1]) / sqrt2 and detail
d = (x[2i] - x[2i+1]) / sqrt2; repeat on a for more levels. Noise lives in small detail coefficients:
soft thresholding d -> sign(d) * max(|d| - T, 0) with T = sigma * sqrt(2 ln N), sigma = median(|d1|) / 0.6745,
then the inverse transform gives the denoised signal. With PyWavelets:
pywt.wavedec(x, 'haar', level=4) / pywt.threshold(d, T, 'soft') / pywt.waverec(coeffs, 'haar').
"""
import numpy as np
import matplotlib.pyplot as plt


def dwt(x, levels):
    a, ds = x.astype(float), []
    for _ in range(levels):
        ds.append((a[0::2] - a[1::2]) / np.sqrt(2))
        a = (a[0::2] + a[1::2]) / np.sqrt(2)
    return a, ds


def idwt(a, ds):
    for d in reversed(ds):
        out = np.empty(2 * len(a))
        out[0::2], out[1::2] = (a + d) / np.sqrt(2), (a - d) / np.sqrt(2)
        a = out
    return a


rng = np.random.default_rng(0)
t = np.linspace(0, 1, 1024)
clean = np.sin(2 * np.pi * 3 * t) + (t > 0.5)
noisy = clean + 0.3 * rng.standard_normal(t.size)
LEVELS = 4
a, ds = dwt(noisy, LEVELS)
sigma = np.median(np.abs(ds[0])) / 0.6745
T = sigma * np.sqrt(2 * np.log(noisy.size))
den = idwt(a, [np.sign(d) * np.maximum(np.abs(d) - T, 0) for d in ds])
rmse = lambda s: np.sqrt(np.mean((s - clean) ** 2))
print(f'sigma {sigma:.3f}, threshold {T:.3f}; RMSE noisy {rmse(noisy):.3f} -> denoised {rmse(den):.3f}')
plt.figure(figsize=(12, 4))
plt.plot(noisy, color='lightgray', label='noisy'); plt.plot(den, label='Haar denoised'); plt.plot(clean, 'k--', lw=1, label='clean')
plt.legend(); plt.tight_layout(); plt.savefig('wavelet_denoise.png', dpi=100); plt.show()
