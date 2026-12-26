"""ICSS-DtS library — CSS / ICS-LoRa for LoRa direct-to-satellite IoT.
Sections: [A] waveforms & detectors  [B] channels  [C] Monte Carlo  [D] exact theory
          [E] unified conditional-SER engine  [F] LEO geometry & link budget  [G] packet / policy layer
Conventions: N = 2**SF samples/symbol at fs = B; |s[n]| = 1; per-sample SNR = 1/sigma^2;
symbol SNR gs = N * SNR * |h|^2; channel normalised to E|h|^2 = 1 unless stated."""
import numpy as np
from scipy import special, integrate
from scipy.stats import ncx2
from scipy.interpolate import PchipInterpolator
from math import comb, factorial

# =====================================================================================[A]
def upchirp(N):
    n = np.arange(N); return np.exp(1j*np.pi*n**2/N)

def lora_symbols(k, N):
    n = np.arange(N)
    return np.exp(1j*np.pi*n[None, :]*(2*np.asarray(k)[:, None] + n[None, :])/N)

def interleave(x):
    """Pi[.]: swap the 2nd and 3rd quarters along the last axis (self-inverse)."""
    N = x.shape[-1]; q = N//4; y = x.copy()
    y[..., q:2*q] = x[..., 2*q:3*q]; y[..., 2*q:3*q] = x[..., q:2*q]
    return y

def ics_symbols(k, beta, N):
    s = lora_symbols(k, N); beta = np.asarray(beta).astype(bool)
    s[beta] = interleave(s[beta]); return s

def impairment(N, eps=0.0, kappa=0.0):
    """Residual CFO eps [bins of B/N] and Doppler-rate kappa [bins drifted per symbol]."""
    n = np.arange(N); return np.exp(1j*2*np.pi*(eps*n/N + kappa*n**2/(2*N**2)))

def detect_css(y, N):
    return np.argmax(np.abs(np.fft.fft(y*np.conj(upchirp(N))[None, :], axis=1)), axis=1)

def detect_ics(y, N):
    cd = np.conj(upchirp(N))[None, :]
    A1 = np.abs(np.fft.fft(y*cd, axis=1)); A2 = np.abs(np.fft.fft(interleave(y)*cd, axis=1))
    k1, k2 = A1.argmax(1), A2.argmax(1); i = np.arange(len(k1))
    bh = A2[i, k2] > A1[i, k1]
    return np.where(bh, k2, k1), bh

def popcount(x):
    x = np.asarray(x, dtype=np.int64); c = np.zeros_like(x)
    while np.any(x): c += x & 1; x >>= 1
    return c

# =====================================================================================[B]
SR_STATES = {   # Abdi et al., IEEE TWC 2003 (b, m, Omega)
    "FHS": (0.063, 0.739, 8.97e-4),     # frequent heavy shadowing
    "AS":  (0.126, 10.1, 0.835),        # average shadowing
    "ILS": (0.158, 19.4, 1.29),         # infrequent light shadowing
}
SR_STATES_INT = {"FHS-m1": (0.063, 1, 0.0007), "AS-m5": (0.251, 5, 0.279), "ILS-m10": (0.158, 10, 1.29)}

def sr_normalise(b, m, Om):
    P = 2*b + Om; return b/P, m, Om/P

def sr_pdf(x, b, m, Om):
    x = np.asarray(x, float)
    alpha = (2*b*m/(2*b*m + Om))**m/(2*b); beta = 1/(2*b); delta = Om/(2*b*(2*b*m + Om))
    return alpha*np.exp(-(beta - delta)*x)*special.hyp1f1(1 - m, 1, -delta*x)   # Kummer-transformed

def sr_pdf0(b, m, Om):
    return (2*b*m/(2*b*m + Om))**m/(2*b)

def sr_sample(n, b, m, Om, rng):
    Z2 = rng.gamma(m, Om/m, n)
    return np.sqrt(Z2)*np.exp(1j*rng.uniform(0, 2*np.pi, n)) + np.sqrt(b)*(rng.standard_normal(n) + 1j*rng.standard_normal(n))

def draw_gain(n, channel, rng):
    if channel == "awgn": return np.ones(n, complex)
    if channel == "rayleigh": return (rng.standard_normal(n) + 1j*rng.standard_normal(n))/np.sqrt(2)
    b, m, Om = channel; return sr_sample(n, b, m, Om, rng)

# =====================================================================================[C]
def mc_ser(SF, snr_db_list, scheme="css", channel="awgn", eps=0.0, kappa=0.0,
           target_err=300, max_sym=1_000_000, batch=4000, seed=1, per_beta=False):
    """Symbol-level Monte Carlo with block fading (one gain per symbol) and deterministic impairment."""
    N = 2**SF; rng = np.random.default_rng(seed); bits = SF + (scheme == "ics")
    imp = impairment(N, eps, kappa)[None, :]
    batch = max(64, min(batch, 2**22//N))
    out = {"snr_db": np.asarray(snr_db_list, float), "SER": [], "BER": [], "nsym": [], "SER_b0": [], "SER_b1": []}
    for s in snr_db_list:
        sig = np.sqrt(10**(-s/10)); ns = ne = nb = 0; e0 = n0 = e1 = n1 = 0
        while ne < target_err and ns < max_sym:
            k = rng.integers(0, N, batch); b = rng.integers(0, 2, batch) if scheme == "ics" else np.zeros(batch, int)
            h = draw_gain(batch, channel, rng)[:, None]
            w = sig/np.sqrt(2)*(rng.standard_normal((batch, N)) + 1j*rng.standard_normal((batch, N)))
            y = ics_symbols(k, b, N)*imp*h + w
            if scheme == "css": kh = detect_css(y, N); err = kh != k; be = popcount(kh ^ k)
            else:
                kh, bh = detect_ics(y, N); bb = b.astype(bool)
                err = (kh != k) | (bh != bb); be = popcount(kh ^ k) + (bh != bb)
            ns += batch; ne += int(err.sum()); nb += int(be.sum())
            e0 += int(err[b == 0].sum()); n0 += int((b == 0).sum()); e1 += int(err[b == 1].sum()); n1 += int((b == 1).sum())
        out["SER"].append(ne/ns); out["BER"].append(nb/(ns*bits)); out["nsym"].append(ns)
        out["SER_b0"].append(e0/max(n0, 1)); out["SER_b1"].append(e1/max(n1, 1))
    for key in ("SER", "BER", "nsym", "SER_b0", "SER_b1"): out[key] = np.array(out[key])
    return out

# =====================================================================================[D]
def css_ser_awgn(SF, snr_db):
    """Exact (integral form, scaled Bessel) SER of non-coherent CSS in AWGN."""
    N = 2**SF; out = []
    for s in np.atleast_1d(snr_db):
        g = N*10**(s/10)
        f = lambda t: (special.i0e(2*np.sqrt(g*t))*np.exp(-(np.sqrt(t) - np.sqrt(g))**2)
                       * -np.expm1((N - 1)*np.log1p(-np.exp(-t)))) if t > 0 else 1.0
        lo, hi = max(0.0, np.sqrt(g) - 12)**2, (np.sqrt(g) + 12)**2
        pts = sorted({0.0, lo, g, hi, hi + 50.0})
        out.append(sum(integrate.quad(f, a, b, limit=400, epsabs=0, epsrel=1e-10)[0] for a, b in zip(pts[:-1], pts[1:])))
    return np.array(out)

def css_ser_rayleigh(SF, snr_db):
    """Lemma 1: Ps = 1 - Gamma(N)Gamma(a+1)/Gamma(N+a), a = 1/(1 + N*SNR)."""
    N = 2**SF; a = 1/(1 + N*10**(np.asarray(snr_db, float)/10))
    return -np.expm1(special.gammaln(N) + special.gammaln(a + 1) - special.gammaln(N + a))

def _beta_derivs(c, N, kmax):
    B = np.exp(special.betaln(c, N))
    g = [None] + [special.polygamma(j - 1, c) - special.polygamma(j - 1, c + N) for j in range(1, kmax + 1)]
    D = [B]
    for k in range(1, kmax + 1): D.append(sum(comb(k - 1, j)*D[j]*g[k - j] for j in range(k)))
    return D

def css_ser_sr_exact(SF, snr_db, b, m, Om):
    """Theorem 1 (integer m): Ps = 1 - a' sum_k zeta'(k) (-1)^k d^k/dc^k B(c,N) |_{c=beta'-delta'}."""
    m = int(round(m)); N = 2**SF; out = []
    for s in np.atleast_1d(snr_db):
        gs = N*10**(s/10); bp, Op = b*gs + 0.5, Om*gs
        al = (2*bp*m/(2*bp*m + Op))**m/(2*bp); be = 1/(2*bp); de = Op/(2*bp*(2*bp*m + Op))
        D = _beta_derivs(be - de, N, m - 1)
        pc = sum((-1)**k*special.poch(1 - m, k)*de**k/factorial(k)**2*(-1)**k*D[k] for k in range(m))
        out.append(1 - al*pc)
    return np.array(out)

def harmonic(n): return special.digamma(n + 1) + np.euler_gamma

def css_ser_highsnr(SF, snr_db, f0):
    """Corollary 1: Ps ~ f_{|h|^2}(0) * H_{N-1} / (N * SNR) for any fading with f(0) > 0."""
    return f0*harmonic(2**SF - 1)/(2**SF*10**(np.asarray(snr_db, float)/10))

def p2_corr(gs, rho):
    """Pairwise error of non-coherent detection between equal-energy signals with |corr| rho:
       1/2 [ (1 - Q1(b,a)) + Q1(a,b) ],  a,b = sqrt(gs/2 (1 -/+ sqrt(1-rho^2)))  (cancellation-free)."""
    s = np.sqrt(1 - np.asarray(rho)**2); a2 = gs/2*(1 - s); b2 = gs/2*(1 + s)
    return 0.5*(ncx2.cdf(a2, 2, b2) + ncx2.sf(b2, 2, a2))

# =====================================================================================[E]
_GL_X, _GL_W = np.polynomial.legendre.leggauss(56)
_GLP_X, _GLP_W = np.polynomial.legendre.leggauss(20)

def _t_edges(lam0, lam_c):
    a = np.sqrt(lam0); top = max(a, np.sqrt(lam_c)) + 10.0
    return np.unique(np.array([0, max(a - 7, 0)**2, max(a - 3, 0)**2, max(a - 1, 0)**2, lam0,
                               (a + 2)**2, (a + 5)**2, top**2, top**2 + 60]))

def _U1H(y, N): return np.conj(upchirp(N))**-1*0 + upchirp(N)*np.fft.ifft(y)*np.sqrt(N)   # U1^H y
def _U2H(y, N): return interleave((upchirp(N)*np.fft.ifft(y)*np.sqrt(N))[None, :])[0]
def _U1(x, N):  return np.fft.fft(x*np.conj(upchirp(N)))/np.sqrt(N)
def _U2(x, N):  return np.fft.fft(interleave(x[None, :])[0]*np.conj(upchirp(N)))/np.sqrt(N)

def coupling(SF, beta):
    """Column of the exact branch-to-branch map: Z_other = T Z_own (T unitary). Returns T[:, 0]."""
    N = 2**SF; e0 = np.zeros(N, complex); e0[0] = 1
    return _U2(_U1H(e0, N), N) if beta == 0 else _U1(_U2H(e0, N), N)

def cross_rhos(SF): return np.abs(coupling(SF, 0))

def responses(SF, scheme, beta=0, eps=0.0, kappa=0.0):
    N = 2**SF
    s = ics_symbols(np.array([0]), np.array([beta]), N)[0]*impairment(N, eps, kappa)
    cd = np.conj(upchirp(N)); r1 = np.fft.fft(s*cd)/N
    return (r1, None) if scheme == "css" else (r1, np.fft.fft(interleave(s[None, :])[0]*cd)/N)

def cond_ser(gs, SF, scheme="css", beta=0, eps=0.0, kappa=0.0, K=48):
    """Proposition 1 (unified conditional SER). Own-branch competitors: exact (unitary DFT).
    Other-branch competitors (ICS): exact Gaussian law conditioned on the own bin z0
    (mean tk*z0 + offset, variance 1-|tk|^2), treated as conditionally independent.
    Symbol index k = 0 w.l.o.g. (k-invariance verified numerically)."""
    N = 2**SF; r1, r2 = responses(SF, scheme, beta, eps, kappa)
    rA, rB = (r1, r2) if (scheme == "css" or beta == 0) else (r2, r1)
    sq = np.sqrt(gs); muA = sq*rA
    lamA = np.abs(muA[1:])**2; lamAk = np.sort(lamA)[::-1][:K]; n_cent = len(lamA) - len(lamAk)
    lam0 = abs(muA[0])**2
    if scheme == "ics":
        tk = coupling(SF, beta); muB = sq*rB
        offs = (muB - tk*muA[0])*np.exp(-1j*np.angle(muA[0]))
        var = np.maximum(1 - np.abs(tk)**2, 1e-12)
        sel = np.argsort(np.abs(tk)**2 + np.abs(offs)**2/max(gs, 1e-12))[::-1][:K]
        n_cent += N - len(sel); tk, offs, var = tk[sel], offs[sel], var[sel]
        phase = np.max(np.abs(offs)) > 1e-9*max(sq, 1)
    tot = 0.0
    for a, b_ in (lambda e: zip(e[:-1], e[1:]))(_t_edges(lam0, lamAk.max() if len(lamAk) else 0.0)):
        t = 0.5*(b_ - a)*_GL_X + 0.5*(b_ + a); w = 0.5*(b_ - a)*_GL_W
        ft = special.i0e(2*np.sqrt(lam0*t))*np.exp(-(np.sqrt(t) - np.sqrt(lam0))**2)
        logF = n_cent*np.log(-np.expm1(-t))
        if len(lamAk): logF = logF + np.log(np.maximum(special.chndtr(2*t[None, :], 2, 2*lamAk[:, None]), 1e-300)).sum(0)
        if scheme == "css":
            tot += np.sum(w*ft*(-np.expm1(logF))); continue
        if not phase:
            v = var[:, None]
            FB = special.chndtr(2*t[None, :]/v, 2, 2*np.abs(tk[:, None])**2*t[None, :]/v)
            tot += np.sum(w*ft*(-np.expm1(logF + np.log(np.maximum(FB, 1e-300)).sum(0)))); continue
        kv = 2*np.sqrt(lam0*t); W = np.minimum(np.pi, 9.0/np.sqrt(np.maximum(kv, 1e-12)))
        ph = W[:, None]*_GLP_X[None, :]; wp = W[:, None]*_GLP_W[None, :]
        vm = np.exp(kv[:, None]*(np.cos(ph) - 1))/(2*np.pi*special.i0e(kv)[:, None])
        m_ = tk[:, None, None]*(np.sqrt(t)[:, None]*np.exp(1j*ph))[None] + offs[:, None, None]
        v = var[:, None, None]
        FB = special.chndtr(2*t[None, :, None]/v, 2, 2*np.abs(m_)**2/v)
        tot += np.sum(w*ft*np.sum(wp*vm*(-np.expm1(logF[:, None] + np.log(np.maximum(FB, 1e-300)).sum(0))), 1))
    return min(max(tot, 0.0), 1.0)

def cond_ser_avg(gs, SF, scheme="css", eps=0.0, kappa=0.0, K=48):
    if scheme == "css": return cond_ser(gs, SF, "css", 0, eps, kappa, K)
    return 0.5*(cond_ser(gs, SF, "ics", 0, eps, kappa, K) + cond_ser(gs, SF, "ics", 1, eps, kappa, K))

def ics_ser_union(gs, SF):
    """Corollary 2 (closed form): Ps_ICS ~ 1 - (1 - Ps_CSS)(1 - sum_j P2(gs, |T_j0|))."""
    rh = cross_rhos(SF); rh = rh[rh > 1e-7]
    pc = 1 - cond_ser(gs, SF, "css", K=1)
    return 1 - pc*(1 - np.minimum(np.sum(p2_corr(gs, rh)), 1))

def fading_average(ps_of_gain, b, m, Om, n=1500):
    u = np.linspace(-30, np.log(60*(2*b + Om)), n); x = np.exp(u)
    return np.trapezoid(ps_of_gain(x)*sr_pdf(x, b, m, Om)*x, u)

class SERTable:
    """Conditional SER Ps(gs; eps, kappa) on a grid, interpolated in (log gs, eps, kappa) (log-SER, PCHIP in gs)."""
    def __init__(self, SF, scheme, eps_grid, kappa_grid, lg_grid, K=48):
        self.SF, self.scheme = SF, scheme
        self.eps, self.kap, self.lg = np.asarray(eps_grid), np.asarray(kappa_grid), np.asarray(lg_grid)
        self.L = np.empty((len(self.kap), len(self.eps), len(self.lg)))
        for a, kp in enumerate(self.kap):
            for i, e in enumerate(self.eps):
                for j, lg in enumerate(self.lg):
                    self.L[a, i, j] = np.log(max(cond_ser_avg(np.exp(lg), SF, scheme, e, kp, K), 1e-300))
    def __call__(self, gs, eps, kappa):
        gs = np.asarray(gs, float); lg = np.log(np.maximum(gs, 1e-30))
        e = np.clip(eps, self.eps[0], self.eps[-1]); kp = np.clip(kappa, self.kap[0], self.kap[-1])
        def at_k(a):
            i = np.clip(np.searchsorted(self.eps, e) - 1, 0, len(self.eps) - 2)
            wi = (e - self.eps[i])/(self.eps[i + 1] - self.eps[i])
            row = (1 - wi)*self.L[a, i] + wi*self.L[a, i + 1]
            return PchipInterpolator(self.lg, row, extrapolate=True)(np.clip(lg, self.lg[0], self.lg[-1]))
        if len(self.kap) == 1: out = at_k(0)
        else:
            a = int(np.clip(np.searchsorted(self.kap, kp) - 1, 0, len(self.kap) - 2))
            wa = (kp - self.kap[a])/(self.kap[a + 1] - self.kap[a])
            out = (1 - wa)*at_k(a) + wa*at_k(a + 1)
        out = np.exp(out)
        out = np.where(eps > self.eps[-1], 1.0, out); out = np.where(eps < self.eps[0], 1.0, out)
        return np.clip(out, 0, 1)

# =====================================================================================[F]
C0, RE, MU = 299_792_458.0, 6_371e3, 3.986004418e14

def leo_pass(h=550e3, theta_max_deg=90.0, theta_min_deg=10.0, fc=868e6, dt=1.0):
    """Circular orbit, spherical non-rotating Earth. Returns dict of time series over the visible pass."""
    r = RE + h; w = np.sqrt(MU/r**3); thm = np.radians(theta_max_deg)
    psi0 = np.arccos(RE*np.cos(thm)/r) - thm
    t = np.arange(-1200, 1200 + dt, dt)
    cpsi = np.cos(psi0)*np.cos(w*t)
    d = np.sqrt(RE**2 + r**2 - 2*RE*r*cpsi)
    elev = np.degrees(np.arcsin((r*cpsi - RE)/d))
    ddot = RE*r*w*np.cos(psi0)*np.sin(w*t)/d
    dddot = (RE*r*w**2*np.cos(psi0)*np.cos(w*t) - ddot**2)/d
    vis = elev >= theta_min_deg
    return {"t": t[vis] - t[vis][0], "elev": elev[vis], "d": d[vis], "fD": -fc*ddot[vis]/C0,
            "fDdot": -fc*dddot[vis]/C0, "fc": fc, "h": h}

LINK = dict(Pt_dBm=14.0, Gt_dBi=2.15, Gr_dBi=3.0, L_misc_dB=3.0, NF_dB=4.0, B=125e3)

def snr_db_link(d, fc, link=LINK):
    fspl = 20*np.log10(4*np.pi*d*fc/C0)
    noise = -174 + 10*np.log10(link["B"]) + link["NF_dB"]
    return link["Pt_dBm"] + link["Gt_dBi"] + link["Gr_dBi"] - fspl - link["L_misc_dB"] - noise

def shadow_state(elev_deg, edges=(25.0, 55.0)):
    """Scenario assumption (configurable): heavy below 25 deg, average 25-55 deg, light above 55 deg."""
    return np.where(elev_deg < edges[0], "FHS", np.where(elev_deg < edges[1], "AS", "ILS"))

# =====================================================================================[G]
PREAMBLE_SYM = 12.25            # 8 up-chirps + 2 sync + 2.25 SFD
EST_CENTER = 4.0                # CFO estimated over the 8 up-chirps -> centre at symbol 4

def packet_symbols(SF, scheme, payload_bytes=20):
    bits = 8*payload_bytes + 16                              # payload + CRC-16 (uncoded PHY model)
    return int(np.ceil(bits/(SF + (scheme == "ics"))))

def toa(SF, scheme, payload_bytes=20, B=125e3):
    return (PREAMBLE_SYM + packet_symbols(SF, scheme, payload_bytes))*2**SF/B

def drift_profile(SF, scheme, fDdot_res, payload_bytes=20, B=125e3, eps0=0.0):
    """Residual CFO (bins) of each payload symbol and Doppler-rate kappa (bins/symbol)."""
    N = 2**SF; Ts = N/B; L = packet_symbols(SF, scheme, payload_bytes)
    dt = (PREAMBLE_SYM - EST_CENTER + np.arange(L) + 0.5)*Ts
    return eps0 + fDdot_res*dt*N/B, fDdot_res*N**2/B**2

def per_packet(table, SF, scheme, snr_db, fDdot_res, state, payload_bytes=20, eps0=0.0, nx=900):
    """PER over SR block fading (one gain per packet): 1 - E_x[ prod_l (1 - Ps(gs x; eps_l, kappa)) ]."""
    b, m, Om = sr_normalise(*SR_STATES[state])
    eps_l, kap = drift_profile(SF, scheme, fDdot_res, payload_bytes, eps0=eps0)
    gs = 2**SF*10**(snr_db/10)
    u = np.linspace(-30, np.log(60.0), nx); x = np.exp(u)
    logS = np.zeros_like(x)
    for e in eps_l: logS += np.log1p(-np.minimum(table(gs*x, e, kap), 1 - 1e-16))
    f = sr_pdf(x, b, m, Om)*x
    return 1 - np.trapezoid(np.exp(logS)*f, u)

def mc_packets(SF, scheme, snr_db, fDdot_res, state, n_pkt=2000, payload_bytes=20, eps0=0.0, seed=0, chunk=None):
    """Packet-level Monte Carlo: SR gain per packet, drifting residual CFO, AWGN, ICS/CSS detection."""
    N = 2**SF; rng = np.random.default_rng(seed)
    b, m, Om = sr_normalise(*SR_STATES[state])
    eps_l, kap = drift_profile(SF, scheme, fDdot_res, payload_bytes, eps0=eps0)
    L = len(eps_l); sig = np.sqrt(10**(-snr_db/10))
    imps = np.stack([impairment(N, e, kap) for e in eps_l])            # (L, N)
    chunk = chunk or max(1, 2**21//(N*L)); fails = 0; done = 0
    while done < n_pkt:
        P = min(chunk, n_pkt - done)
        h = sr_sample(P, b, m, Om, rng)[:, None, None]
        k = rng.integers(0, N, (P, L)); bb = rng.integers(0, 2, (P, L)) if scheme == "ics" else np.zeros((P, L), int)
        s = ics_symbols(k.ravel(), bb.ravel(), N).reshape(P, L, N)
        y = (s*imps[None]*h + sig/np.sqrt(2)*(rng.standard_normal((P, L, N)) + 1j*rng.standard_normal((P, L, N)))).reshape(P*L, N)
        if scheme == "css": err = (detect_css(y, N) != k.ravel())
        else:
            kh, bh = detect_ics(y, N); err = (kh != k.ravel()) | (bh != bb.ravel().astype(bool))
        fails += int(err.reshape(P, L).any(1).sum()); done += P
    return fails/n_pkt
