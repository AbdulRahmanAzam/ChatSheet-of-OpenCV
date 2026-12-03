"""Lab 06 Task 3: Anomaly Detection in Sensor Data Using Wavelet Transformation

Run: python L06_T03.py [sensor.csv]
     (one numeric column, or the last column of a CSV; without a file a sample machine-vibration signal
      with 4 injected faults is generated, so the result can be checked)

Approach:
1. Sample data: a machine signal = slow drift + 50-cycle vibration + sensor noise, with injected anomalies
   (two spikes, one short burst of high-frequency vibration, one step jump) at known positions.
2. Wavelet transform: 4-level Haar discrete wavelet transform written with NumPy (pywt.wavedec(x, 'haar', 4)
   gives the same coefficients). Each level splits the signal into approximation (averages) and detail
   (differences) halves.
3. Denoising: soft-threshold the detail coefficients with the universal threshold
   sigma * sqrt(2 ln N), sigma = median(|d1|) / 0.6745 (noise estimate from the finest level), then invert.
4. Residual = signal - coarse approximation (the level-4 approximation alone, i.e. the normal slow
   behaviour). Two detectors on the residual, both with robust (median/MAD) statistics:
   - point anomalies (spikes, jumps): |residual - median| > K * robust std;
   - burst anomalies (abnormal vibration): the energy of the finest detail level d1 in a sliding window
     of WIN samples is more than K robust std above its median.
   Neighbouring hits are merged into events.
5. Plots: (1) sensor data and denoised signal, (2) residuals with detected anomalies and threshold.

Observations:
- Normal vibration is smooth at coarse scales and is kept by the denoised signal; anomalies are sudden,
  so their energy sits in the fine detail coefficients and they stand out in the residual.
- Detected events are printed with their sample positions and compared with the injected ones.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt

LEVELS = 4
K = 5.0               # anomaly = more than K robust standard deviations from the median
WIN = 16              # samples in the sliding energy window (burst detector)


def haar_dwt(x, levels):
    a, details = x.astype(float), []
    for _ in range(levels):
        details.append((a[0::2] - a[1::2]) / np.sqrt(2))
        a = (a[0::2] + a[1::2]) / np.sqrt(2)
    return a, details


def haar_idwt(a, details):
    for d in reversed(details):
        out = np.empty(2 * len(a))
        out[0::2], out[1::2] = (a + d) / np.sqrt(2), (a - d) / np.sqrt(2)
        a = out
    return a


def sample_signal(n=2048, seed=7):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = 0.002 * t + np.sin(2 * np.pi * t / 50) + 0.25 * rng.standard_normal(n)
    truth = {'spike': [400, 1500], 'burst': (900, 960), 'step': 1800}
    x[400] += 4.0
    x[1500] -= 3.5
    x[900:960] += 1.5 * np.sin(2 * np.pi * np.arange(60) / 4)
    x[1800:] += 2.5
    return x, truth


if len(sys.argv) > 1:
    try:
        raw = np.genfromtxt(sys.argv[1], delimiter=',', skip_header=0)
        x = (raw[:, -1] if raw.ndim > 1 else raw)
        x = x[np.isfinite(x)]
    except OSError:
        print(f'Error: could not load {sys.argv[1]}')
        sys.exit(1)
    truth = None
else:
    x, truth = sample_signal()
n = len(x)
pad = (-n) % (2 ** LEVELS)
xp = np.pad(x, (0, pad), mode='edge')

a, det = haar_dwt(xp, LEVELS)
sigma = np.median(np.abs(det[0])) / 0.6745
thr = sigma * np.sqrt(2 * np.log(len(xp)))
den = [np.sign(d) * np.maximum(np.abs(d) - thr, 0) for d in det]
denoised = haar_idwt(a, den)[:n]
# Normal signal = coarse approximation only; the residual keeps every fast change (where anomalies live).
smooth = haar_idwt(a, [np.zeros_like(d) for d in det])[:n]
residual = x - smooth
med = np.median(residual)
rstd = np.median(np.abs(residual - med)) / 0.6745
score = np.abs(residual - med) / rstd
point_hits = np.flatnonzero(score > K)
# burst detector: windowed energy of the finest detail coefficients (one d1 value per 2 samples)
e = np.convolve(det[0] ** 2, np.ones(WIN // 2) / (WIN // 2), mode='same')
e_med = np.median(e)
e_std = np.median(np.abs(e - e_med)) / 0.6745
burst_hits = np.flatnonzero(e > e_med + K * e_std) * 2
burst_hits = burst_hits[burst_hits < n]
hits = np.unique(np.r_[point_hits, burst_hits, np.minimum(burst_hits + 1, n - 1)])

events, start = [], None
for i, j in zip(hits, list(hits[1:]) + [None]):
    start = i if start is None else start
    if j is None or j - i > 10:
        events.append((int(start), int(i)))
        start = None

print(f'{n} samples, Haar DWT {LEVELS} levels, noise sigma {sigma:.3f}, universal threshold {thr:.3f}')
print(f'Anomaly rule: |residual - median| > {K} x robust std ({K * rstd:.3f})')
print(f'{"event":<7}{"from":>6}{"to":>6}{"peak score":>12}  type')
for i, (s, t) in enumerate(events, 1):
    kind = 'burst (vibration)' if t - s > 2 * WIN else 'spike / jump'
    print(f'{i:<7}{s:>6}{t:>6}{score[s:t + 1].max():>12.1f}  {kind}')
if truth:
    print('Injected anomalies:', truth)

fig, axes = plt.subplots(2, 1, figsize=(16, 9), sharex=True)
axes[0].plot(x, color='lightgray', lw=0.8, label='sensor data')
axes[0].plot(denoised, color='navy', lw=1.2, label='wavelet denoised')
axes[0].set_title('Sensor data and denoised signal'); axes[0].legend()
axes[1].plot(residual, color='gray', lw=0.8, label='residual (signal - coarse approximation)')
axes[1].axhline(med + K * rstd, color='orange', ls='--', label=f'threshold +/- {K} robust std')
axes[1].axhline(med - K * rstd, color='orange', ls='--')
axes[1].scatter(hits, residual[hits], color='red', s=14, zorder=3, label='detected anomalies')
for s, t in events:
    axes[0].axvspan(s - 3, t + 3, color='red', alpha=0.25)
axes[1].set_title(f'Residuals and detected anomalies ({len(events)} events)'); axes[1].legend()
axes[1].set_xlabel('sample')
plt.tight_layout()
plt.savefig('L06-T03_result.png', dpi=110, bbox_inches='tight')
plt.show()
