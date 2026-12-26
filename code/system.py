"""Pass-level (system) evaluation.

PER model (eq. 20):  PER = 1 - E_X[ prod_l (1 - Ps(gs X; eps_l, kappa)) ],  one shadowed-Rician gain per packet,
eps_l = f_res (8.25 + l) Ts N/B,  kappa = f_res N^2/B^2,  f_res = eta * fDdot(t).
Ps(gs; eps, kappa) comes from Monte Carlo SER tables (GPU part 4), interpolated in log-SER over Es/N0 (dB),
linearly over eps and kappa.

Schedules
  rule99  : every transmission of ToA is followed by >= 99 ToA of silence (submitted paper; conservative);
            first opportunity uniform over one 100 ToA cycle (256 offsets averaged).
  hourly  : ETSI EN 300 220 duty cycle measured over one hour: total airtime in the hour <= 1 % (36 s);
            the device spends its whole hourly budget inside the pass (best case for every scheme).
Policies
  every   : transmit at every opportunity (goodput policy)
  rel     : transmit only when PER <= 0.1 (reliability policy)
"""
import json, math
import numpy as np
from scipy import special

C0, RE, MU = 299_792_458.0, 6_371e3, 3.986004418e14
BW = 125e3
LINK = dict(Pt_dBm=14.0, Gt_dBi=2.15, Gr_dBi=3.0, L_misc_dB=3.0, NF_dB=4.0)
SR = {"FHS": (0.063, 0.739, 8.97e-4), "AS": (0.126, 10.1, 0.835), "ILS": (0.158, 19.4, 1.29)}
KSIZE = {"LoRa": 1, "ICS": 2, "SSK": 2, "PS-ICS": 2, "SSK-ICS": 4, "SSK-PS-ICS": 4, "OPT-4": 4, "OPT-8": 8,
         "EICS": 32, "LC-32": 32, "PGL-32": 32, "SSK-PGL-16": 32}
PREAMBLE = 12.25          # 8 up-chirps + 2 sync + 2.25 SFD
HEADER = 8                # explicit header block (LoRa mode, CR 4/8, reduced rate SF-2): 8 symbols
LDRO = False              # low-data-rate optimisation not applied (stated in the paper)

# ------------------------------------------------------------------ geometry and link
def leo_pass(h=550e3, theta_max_deg=90.0, theta_min_deg=10.0, fc=868e6, dt=1.0):
    r = RE + h; w = np.sqrt(MU / r**3); thm = np.radians(theta_max_deg)
    psi0 = np.arccos(RE * np.cos(thm) / r) - thm
    t = np.arange(-1500, 1500 + dt, dt)
    cpsi = np.cos(psi0) * np.cos(w * t)
    d = np.sqrt(RE**2 + r**2 - 2 * RE * r * cpsi)
    elev = np.degrees(np.arcsin((r * cpsi - RE) / d))
    ddot = RE * r * w * np.cos(psi0) * np.sin(w * t) / d
    dddot = (RE * r * w**2 * np.cos(psi0) * np.cos(w * t) - ddot**2) / d
    vis = elev >= theta_min_deg
    return {"t": t[vis] - t[vis][0], "elev": elev[vis], "d": d[vis], "fD": -fc * ddot[vis] / C0,
            "fDdot": -fc * dddot[vis] / C0, "fc": fc, "h": h}

def snr_db_link(d, fc, link=LINK):
    fspl = 20 * np.log10(4 * np.pi * d * fc / C0)
    noise = -174 + 10 * np.log10(BW) + link["NF_dB"]
    return link["Pt_dBm"] + link["Gt_dBi"] + link["Gr_dBi"] - fspl - link["L_misc_dB"] - noise

def shadow_state(elev, edges=(25.0, 55.0)):
    return np.where(elev < edges[0], "FHS", np.where(elev < edges[1], "AS", "ILS"))

# ------------------------------------------------------------------ SR fading quadrature
def sr_params(state, normalise=True):
    b, m, Om = SR[state]
    if normalise:
        p = 2 * b + Om; b, Om = b / p, Om / p
    return b, m, Om

def sr_pdf(x, b, m, Om):
    alpha = (2 * b * m / (2 * b * m + Om))**m / (2 * b); beta = 1 / (2 * b); delta = Om / (2 * b * (2 * b * m + Om))
    return alpha * np.exp(-(beta - delta) * x) * special.hyp1f1(1 - m, 1, -delta * x)

_U = np.linspace(-30, np.log(60.0), 1200); _X = np.exp(_U)
_W = {}
def sr_weights(state, normalise=True):
    key = (state, normalise)
    if key not in _W:
        b, m, Om = sr_params(state, normalise)
        f = sr_pdf(_X, b, m, Om) * _X
        w = f * np.gradient(_U); _W[key] = w / w.sum() * min(1.0, w.sum())
    return _W[key]

# ------------------------------------------------------------------ SER tables
class Table:
    """log SER over Es/N0 (dB) for each (eps, kappa) node; extrapolation beyond the last MC point
    with the slope of the last two resolved points (in log SER per dB); SER floors kept."""
    def __init__(self, tab):
        self.SF = tab["SF"]; self.beta = tab["beta"]; self.eps = np.array(sorted(tab["eps"]))
        self.kap = np.array(sorted(tab["kappa"], reverse=True))       # kappa <= 0: [0, k1] -> ascending abs
        self.kap = np.array(sorted(tab["kappa"]))
        self.rows = {}
        for key, pts in tab["rows"].items():
            e, k = map(float, key.split("|"))
            x = np.array([p[0] for p in pts]) + 10 * np.log10(self.beta)          # Es/N0 dB
            ser = np.array([max(p[1], 0.5) / p[2] for p in pts])
            ok = np.array([p[1] >= 5 for p in pts])
            self.rows[(round(e, 2), round(k, 5))] = (x, np.log(np.clip(ser, 1e-300, 1)), ok)
    def _row(self, e, k, esn0):
        x, ls, ok = self.rows[(round(e, 2), round(k, 5))]
        xr, lr = x[ok], ls[ok]
        if len(xr) < 2:
            return np.where(esn0 <= x[0], 0.0, -40.0) if len(xr) == 0 else np.full_like(esn0, lr[0])
        out = np.interp(esn0, xr, lr, left=lr[0])                                  # below the table: hold the lowest point (near 1 - 1/(KN) once extended)
        slope = (lr[-1] - lr[-2]) / (xr[-1] - xr[-2])
        floor = abs(lr[-1] - lr[-2]) < 0.05 * abs(xr[-1] - xr[-2])                 # flat -> floor
        hi = esn0 > xr[-1]
        out[hi] = lr[-1] if floor else lr[-1] + min(slope, 0.0) * (esn0[hi] - xr[-1])
        return np.minimum(out, 0.0)
    def __call__(self, esn0_db, eps, kappa):
        esn0_db = np.atleast_1d(np.asarray(esn0_db, float))
        if eps < self.eps[0] or eps > self.eps[-1]:
            return np.ones_like(esn0_db)
        i = int(np.clip(np.searchsorted(self.eps, eps) - 1, 0, len(self.eps) - 2))
        we = (eps - self.eps[i]) / (self.eps[i + 1] - self.eps[i])
        kk = np.clip(kappa, self.kap[0], self.kap[-1])
        if len(self.kap) == 1:
            wk, ka, kb = 0.0, self.kap[0], self.kap[0]
        else:
            ka, kb = self.kap[0], self.kap[-1]; wk = (kk - ka) / (kb - ka)
        def at(k):
            return (1 - we) * self._row(self.eps[i], k, esn0_db) + we * self._row(self.eps[i + 1], k, esn0_db)
        ls = (1 - wk) * at(ka) + wk * at(kb) if len(self.kap) > 1 else at(ka)
        return np.exp(ls)

def load_tables(path, low_path=None):
    """MC SER tables (part 4). If low_path is given (part 6, 'L|SF|scheme' entries), every row is extended
    downwards with the low-SNR points, so that the table reaches the zero-SNR limit 1 - 1/(KN) continuously."""
    R = json.load(open(path)); L = json.load(open(low_path)) if low_path else {}
    T = {}
    for k, v in R.items():
        if k.startswith("T|") and v.get("rows"):
            v = json.loads(json.dumps(v))
            low = L.get("L|SF%d|%s" % (v["SF"], v["scheme"]))
            if low:
                for key, pts in v["rows"].items():
                    lp = low["rows"].get(key, [])
                    x0 = min(p[0] for p in pts)
                    v["rows"][key] = sorted([p for p in lp if p[0] < x0 - 1e-9] + pts, key=lambda p: p[0])
                v["low_extended"] = True
            T[(v["SF"], v["scheme"])] = Table(v)
    return T

# ------------------------------------------------------------------ packet error
def n_symbols(SF, scheme, D, coded=False):
    """Payload symbols AFTER the 8-symbol explicit-header block (standard LoRa time-on-air, CRC on,
    explicit header, LDRO off): the header block also carries 4SF-28 payload bits, the remaining
    R = 8D + 16 - (4SF - 28) bits are sent with beta = SF + log2 K bits per symbol,
    uncoded ceil(R/beta) symbols, or coded (Hamming(7,4), CR 4/7) 7 ceil(R/(4 beta)) symbols.
    For LoRa (K = 1, coded) this is exactly the Semtech formula 8 + ceil((8PL-4SF+28+16)/(4SF))(CR+4)."""
    beta = SF + math.log2(KSIZE[scheme])
    R = max(8 * D + 16 - (4 * SF - 28), 0)
    return 7 * int(math.ceil(R / (4 * beta))) if coded else int(math.ceil(R / beta))

def toa(SF, scheme, D, coded=False):
    return (PREAMBLE + HEADER + n_symbols(SF, scheme, D, coded)) * 2**SF / BW

def per(table, SF, scheme, D, snr_db, state, fres, normalise=True, coded=False):
    """PER for mean per-sample SNR snr_db (E[X]=1 when normalised).
    Coded: a block of 7 symbols decodes if it has at most one symbol error (bound (21))."""
    N = 2**SF; Ts = N / BW; L = n_symbols(SF, scheme, D, coded)
    esn0 = snr_db + 10 * np.log10(N) + 10 * np.log10(_X)
    kap = fres * N * N / BW**2
    P = np.array([np.minimum(table(esn0, fres * (PREAMBLE - 4 + HEADER + l) * Ts * N / BW, kap), 1 - 1e-15) for l in range(L)])
    if not coded:
        logS = np.log1p(-P).sum(0)
    else:
        logS = np.zeros_like(_X)
        for b in range(L // 7):
            p = P[7 * b: 7 * b + 7]; lq = np.log1p(-p); s0 = lq.sum(0)
            s1 = np.sum(np.exp(s0[None, :] - lq) * p, 0)                 # exactly one error
            logS += np.log(np.maximum(np.exp(s0) + s1, 1e-300))
    return float(1 - np.sum(sr_weights(state, normalise) * np.exp(logS)))

# ------------------------------------------------------------------ pass PER profile
def per_profile(table, SF, scheme, D, h=550e3, thmax=90.0, eta=0.05, dt=4.0, fstate_norm=True, edges=(25, 55), coded=False):
    P = leo_pass(h, thmax)
    ts = np.arange(0, P["t"][-1] + 1e-9, dt)
    el = np.interp(ts, P["t"], P["elev"]); d = np.interp(ts, P["t"], P["d"]); fdd = np.interp(ts, P["t"], P["fDdot"])
    snr = snr_db_link(d, P["fc"]); st = shadow_state(el, edges)
    pr = np.array([per(table, SF, scheme, D, s, x, eta * f, normalise=(x != "FHS" or fstate_norm), coded=coded)
                   for s, x, f in zip(snr, st, fdd)])
    return {"t": ts, "per": pr, "elev": el, "snr": snr, "state": st, "T": P["t"][-1]}

# ------------------------------------------------------------------ schedules
def sched_rule99(prof, ToA, D, policy="every", n_off=256, thr=0.1):
    t, p, T = prof["t"], prof["per"], prof["T"]
    cyc = 100 * ToA; out = []; var = []; npk = []
    for o in (np.arange(n_off) + 0.5) / n_off * cyc:
        x = o; deliv = 0.0; v = 0.0; c = 0
        while x + ToA <= T:
            pe = np.interp(x, t, p)
            if policy == "rel" and pe > thr:
                ok = np.where((t >= x) & (p <= thr) & (t + ToA <= T))[0]
                if len(ok) == 0: break
                # first time >= x with PER <= thr (linear interpolation to the crossing)
                j = ok[0]
                if j > 0 and t[j - 1] >= x and p[j - 1] > thr:
                    x = t[j - 1] + (thr - p[j - 1]) / (p[j] - p[j - 1]) * (t[j] - t[j - 1])
                else:
                    x = max(x, t[j])
                if x + ToA > T: break
                pe = min(np.interp(x, t, p), thr)
            deliv += (1 - pe) * 8 * D; v += pe * (1 - pe) * (8 * D)**2; c += 1
            x += cyc
        out.append(deliv); var.append(v); npk.append(c)
    out = np.array(out); var = np.array(var)
    # 95 % interval of the delivered payload of one pass (offset uniform, packet outcomes Bernoulli)
    tot_var = out.var() + var.mean()
    return {"mean": out.mean(), "ci95": 1.96 * math.sqrt(tot_var), "pkts": float(np.mean(npk)),
            "airtime": float(np.mean(npk)) * ToA}

def sched_hourly(prof, ToA, D, policy="every", budget=36.0, thr=0.1, grid=0.5):
    """Spend the hourly 1 % budget (36 s) inside the pass: choose the best non-overlapping packet starts."""
    t, p, T = prof["t"], prof["per"], prof["T"]
    nmax = int(budget // ToA)
    starts = np.arange(0, T - ToA + 1e-9, grid); pe = np.interp(starts, t, p)
    if policy == "rel":
        keep = pe <= thr; starts, pe = starts[keep], pe[keep]
    order = np.argsort(pe); chosen = []
    for j in order:
        if len(chosen) >= nmax: break
        s = starts[j]
        if all(abs(s - c) >= ToA for c in chosen): chosen.append(s)
    pc = np.interp(np.array(chosen), t, p) if chosen else np.zeros(0)
    deliv = float(np.sum((1 - pc) * 8 * D)); v = float(np.sum(pc * (1 - pc) * (8 * D)**2))
    return {"mean": deliv, "ci95": 1.96 * math.sqrt(v), "pkts": len(chosen), "airtime": len(chosen) * ToA}
