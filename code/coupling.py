"""Exact all-bin couplings and the Dirichlet-kernel bound on non-aligned couplings."""
import numpy as np, itertools

def wave(N, m, p, u=1):
    n = np.arange(N); s = np.exp(1j * np.pi * u * n**2 / N + 2j * np.pi * m * n / N)
    B = len(p); Q = N // B
    return s.reshape(B, Q)[np.asarray(p)].reshape(-1)        # (Pi_p x)[bQ+r] = x[p(b)Q+r]

def deint(y, p):
    B = len(p); Q = len(y) // B; out = np.empty((B, Q), complex); out[np.asarray(p)] = y.reshape(B, Q)
    return out.reshape(-1)

def profile(N, pi, pj, ui=1, uj=1):
    """|<x_{k,j}, x_{m,i}>|/N for all k, for every m in Z_B: array (B, N)."""
    n = np.arange(N); B = len(pi); out = np.empty((B, N))
    for m in range(B):
        y = deint(wave(N, m, pi, ui), pj)
        out[m] = np.abs(np.fft.fft(y * np.exp(-1j * np.pi * uj * n**2 / N))) / N
    return out

def rho_pair(N, pi, pj, ui=1, uj=1):
    return profile(N, pi, pj, ui, uj).max()

def dirichlet_bound(N, pi, pj):
    """max over (d0, nu) of (1/N) sum_d c_d |sin(pi nu/B) / sin(pi((d-d0)/B - nu/N))| (aligned: nu=0)."""
    B = len(pi); Q = N // B
    c = np.bincount((np.asarray(pi) - np.asarray(pj)) % B, minlength=B)
    best = c.max() / B                                           # nu = 0: Theorem 1
    nus = np.arange(1, Q); d = np.arange(B)
    for d0 in range(B):
        x = ((d[:, None] - d0) / B - nus[None, :] / N)           # (B, Q-1)
        terms = np.abs(np.sin(np.pi * nus / B))[None, :] / np.abs(np.sin(np.pi * x))
        val = (c[:, None] * terms).sum(0) / N
        best = max(best, val.max())
    return best

def set_rho(N, S, ui=None):
    """All-bin rho_max over all ordered pairs of a set (same or mixed directions)."""
    K = len(S); ui = [1] * K if ui is None else ui
    return max(rho_pair(N, S[a], S[b], ui[a], ui[b]) for a in range(K) for b in range(K) if a != b)
