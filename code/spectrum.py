"""PSD, ACLR and 99 % OBW of interleaved chirp streams (continuous-time model, oversampled).

phase='restart'   : phase restarts at every symbol (as in ICS-LoRa [5]).
phase='continuous': a constant per-symbol phase makes the phase continuous at symbol boundaries
                    (LoRa-like); interleaved symbols keep their internal block discontinuities.
"""
import numpy as np
from scipy.signal import welch

BW = 125e3

def symbol_wave(SF, k, p, u=1, OS=16):
    N = 2**SF; L = N * OS
    t = (np.arange(L) + 0.5) / L                                  # t/Ts
    if u == 1: f = ((k / N + t) % 1.0) - 0.5
    else:      f = -(((t - k / N) % 1.0) - 0.5)
    ph = 2 * np.pi * np.cumsum(f) * N / L                         # 2*pi*int f dt, f in units of Bw, dt = Ts/L
    ph -= ph[0] - np.pi * f[0] * N / L                            # phase 0 at t=0
    x = np.exp(1j * ph); B = len(p); Qs = L // B
    return x.reshape(B, Qs)[np.asarray(p)].reshape(-1)

def stream(SF, perms, dirs=None, nsym=300, OS=16, phase="continuous", seed=0):
    rng = np.random.default_rng(seed); N = 2**SF; K = len(perms)
    dirs = [1] * K if dirs is None else dirs
    out = []; last = 0.0
    for _ in range(nsym):
        i = rng.integers(K); k = rng.integers(N)
        x = symbol_wave(SF, k, perms[i], dirs[i], OS)
        if phase == "continuous":
            x = x * np.exp(1j * (last - np.angle(x[0]))) if out else x
            # keep the end phase of the previous sample sequence: approximate continuity
            last = np.angle(x[-1])
        out.append(x)
    return np.concatenate(out)

def psd(x, SF, OS=16, nseg=8192):
    fs = BW * OS
    f, P = welch(x, fs=fs, window="hann", nperseg=nseg, noverlap=nseg // 2, return_onesided=False, detrend=False)
    o = np.argsort(f); return f[o], P[o]

def aclr(f, P, spacing=200e3, chbw=125e3):
    inb = np.abs(f) <= chbw / 2
    adj = (np.abs(f - spacing) <= chbw / 2) | (np.abs(f + spacing) <= chbw / 2)
    return 10 * np.log10(P[adj].sum() / 2 / P[inb].sum())        # mean of the two adjacent channels

def obw99(f, P):
    c = np.cumsum(P) / P.sum()
    lo = f[np.searchsorted(c, 0.005)]; hi = f[np.searchsorted(c, 0.995)]
    return hi - lo
