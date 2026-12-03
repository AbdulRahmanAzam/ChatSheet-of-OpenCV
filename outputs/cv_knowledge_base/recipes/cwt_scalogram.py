"""Continuous wavelet transform (Morlet) of a signal and its scalogram

Asks: continuous wavelet transform of a signal and plot the scalogram; CWT with morlet wavelet; time frequency analysis with wavelets; wavelet scalogram
Run: python cwt_scalogram.py [signal.csv]      (one value per line; without a file a test chirp is used)

How it works: the CWT correlates the signal with stretched copies of one mother wavelet (Morlet: a cosine
under a Gaussian). Small scales = high frequency, large scales = low frequency. |coefficients| over
(time, scale) is the scalogram: it shows WHEN each frequency happens, which a Fourier transform cannot.
With PyWavelets the same is: coef, freqs = pywt.cwt(signal, scales, 'morl'). Done here in NumPy.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt


def morlet(n, scale, w0=5.0):
    t = (np.arange(n) - n // 2) / scale
    return np.exp(1j * w0 * t) * np.exp(-t ** 2 / 2) / np.sqrt(scale)


def cwt(x, scales):
    out = np.zeros((len(scales), len(x)), complex)
    for i, s in enumerate(scales):
        w = morlet(min(10 * int(s) + 1, 2 * len(x) - 1), s)
        out[i] = np.convolve(x, np.conj(w[::-1]), mode='same')
    return out


fs = 200.0
if len(sys.argv) > 1:
    x = np.loadtxt(sys.argv[1], delimiter=',', ndmin=2)[:, -1]
else:
    t = np.arange(0, 4, 1 / fs)                         # test signal: 5 Hz, then 25 Hz, plus a spike
    x = np.where(t < 2, np.sin(2 * np.pi * 5 * t), np.sin(2 * np.pi * 25 * t))
    x[int(3 * fs)] += 4
scales = np.arange(1, 64)
coef = cwt(x - x.mean(), scales)
freqs = 5.0 / (2 * np.pi * scales) * fs                 # Morlet (w0=5) scale -> frequency in Hz
power = np.abs(coef)
half = len(x) // 2
print(f'{len(x)} samples, {len(scales)} scales')
print(f'strongest frequency, first half: {freqs[power[:, :half].mean(1).argmax()]:.1f} Hz; '
      f'second half: {freqs[power[:, half:].mean(1).argmax()]:.1f} Hz')
fig, axes = plt.subplots(2, 1, figsize=(12, 7))
axes[0].plot(np.arange(len(x)) / fs, x); axes[0].set_title('Signal')
axes[1].imshow(power, aspect='auto', cmap='jet', extent=[0, len(x) / fs, scales[-1], scales[0]])
axes[1].set_title('Scalogram |CWT| (small scale = high frequency)'); axes[1].set_xlabel('time (s)')
axes[1].set_ylabel('scale')
plt.tight_layout(); plt.savefig('scalogram.png', dpi=100, bbox_inches='tight'); plt.show()
