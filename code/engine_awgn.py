"""Multi-branch conditional SER engine (Approximation 1) in AWGN.

Without impairments the other-branch means are T_l0 * z0 exactly (o_l = 0), so the
conditional laws depend on z0 only through t = |z0|^2 and the engine reduces to
    Ps = int f(t) [1 - (1-e^-t)^(N-1) prod_{j!=i,l} G(t; |T_l0|)] dt,
    G(t;c) = 1 - Q1( sqrt(2 c^2 t / (1-c^2)), sqrt(2 t / (1-c^2)) ),
with f(t) = exp(-(t+g)) I0(2 sqrt(t g)), g = gamma_s.  Averaged over transmitted patterns.
"""
import numpy as np
from scipy import special, stats, optimize

def wave(N, m, p, u=1):
    n = np.arange(N); s = np.exp(1j * np.pi * u * n**2 / N + 2j * np.pi * m * n / N)
    B = len(p); Q = N // B
    return s.reshape(B, Q)[np.asarray(p)].reshape(-1)

def deint(y, p):
    B = len(p); Q = len(y) // B; out = np.empty((B, Q), complex); out[np.asarray(p)] = y.reshape(B, Q)
    return out.reshape(-1)

def couplings(SF, perms, dirs, i, m=0):
    """|T_l0^(j,i)| for all j != i and all bins l (flattened), for symbol m of pattern i."""
    N = 2**SF; n = np.arange(N); x = wave(N, m, perms[i], dirs[i]); out = []
    for j in range(len(perms)):
        if j == i: continue
        y = deint(x, perms[j]) * np.exp(-1j * np.pi * dirs[j] * n**2 / N)
        out.append(np.abs(np.fft.fft(y)) / N)
    return np.concatenate(out) if out else np.zeros(0)

def group(c, tol=1e-6, floor=1e-9):
    """Group coupling magnitudes. Bins below `floor` are KEPT as a zero-coupling group with their full
    multiplicity: they are still detector competitors with unit-variance noise (CDF factor 1 - exp(-t),
    pairwise probability P2(g, 0) = exp(-g/2)/2)."""
    c = np.where(c > floor, c, 0.0)
    if c.size == 0: return np.zeros(0), np.zeros(0)
    q = np.round(c / tol).astype(np.int64)
    u, cnt = np.unique(q, return_counts=True)
    return u * tol, cnt

_X, _W = np.polynomial.legendre.leggauss(56)

def _tnodes(g):
    a = np.sqrt(g)
    e = np.array([0.0] + [max(a + s, 0.0)**2 for s in (-9, -6, -4, -2, -1, 0, 1, 2, 4, 6, 9)] + [(a + 14)**2 + 40])
    e = np.unique(e); T = []; W = []
    for lo, hi in zip(e[:-1], e[1:]):
        if hi - lo < 1e-12: continue
        T.append(0.5 * (hi - lo) * _X + 0.5 * (hi + lo)); W.append(0.5 * (hi - lo) * _W)
    return np.concatenate(T), np.concatenate(W)

def ser_given(g, N, cv, cnt):
    """SER for one transmitted pattern with grouped coupling magnitudes cv (counts cnt)."""
    t, w = _tnodes(g)
    f = np.exp(-(np.sqrt(t) - np.sqrt(g))**2) * special.i0e(2 * np.sqrt(t * g))
    logP = (N - 1) * np.log1p(-np.exp(-t))                       # own-branch competitors
    if cv.size:
        v = 1 - cv**2
        sf = stats.ncx2.sf(2 * t[:, None] / v[None, :], 2, 2 * cv[None, :]**2 * t[:, None] / v[None, :])
        logP = logP + (np.log1p(-np.clip(sf, 0, 1 - 1e-300)) * cnt[None, :]).sum(1)
    return float(np.sum(w * f * (-np.expm1(logP))))

class Scheme:
    def __init__(self, SF, perms, dirs=None, m=0):
        self.SF = SF; self.N = 2**SF; self.perms = [np.asarray(p) for p in perms]
        self.K = len(perms); self.dirs = [1] * self.K if dirs is None else list(dirs)
        self.beta = SF + np.log2(self.K)
        self.groups = [group(couplings(SF, self.perms, self.dirs, i, m)) for i in range(self.K)]
    def ser(self, ebn0_db):
        g = self.beta * 10**(ebn0_db / 10)                          # gamma_s = beta * Eb/N0
        return np.mean([ser_given(g, self.N, cv, cnt) for cv, cnt in self.groups])
    def ebn0_for(self, target, lo=-2.0, hi=16.0):
        h = lambda x: np.log(self.ser(x)) - np.log(target)
        return optimize.brentq(h, lo, hi, xtol=1e-4)

def p2(g, rho):
    """Pairwise non-coherent error probability between equal-energy signals with |correlation| rho."""
    s = np.sqrt(np.clip(1 - rho**2, 0, 1))
    a = np.sqrt(g / 2 * (1 - s)); b = np.sqrt(g / 2 * (1 + s))
    q1 = stats.ncx2.sf(b**2, 2, a**2)                          # Q1(a,b)
    return q1 - 0.5 * np.exp(-(a**2 + b**2) / 2 + a * b) * special.i0e(a * b)

def union_ser(S, ebn0_db):
    g = S.beta * 10**(ebn0_db / 10); out = []
    for cv, cnt in S.groups:
        out.append((S.N - 1) * p2(g, 0.0) + np.sum(cnt * p2(g, cv)))
    return float(np.mean(out))

def lower_ser(S, ebn0_db):
    g = S.beta * 10**(ebn0_db / 10)
    return float(np.mean([p2(g, cv.max()) if cv.size else p2(g, 0.0) for cv, _ in S.groups]))

def ebn0_for_fn(fn, S, target, lo=-2.0, hi=20.0):
    return optimize.brentq(lambda x: np.log(fn(S, x)) - np.log(target), lo, hi, xtol=1e-4)
