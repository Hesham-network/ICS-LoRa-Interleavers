# -*- coding: utf-8 -*-
"""
ICS-LoRa GPU part 6 -- standard-frame Doppler-rate runs, packet-level validation and low-SNR extension of the SER tables (single self-contained script).

Paper : Correlation-Guided Interleaver Design for Multi-Bit Interleaved Chirp Spreading LoRa
Needs : python3, numpy, scipy, torch (pre-installed on Kaggle / Colab). No data download.
Run   : Kaggle -> GPU T4 -> "Save & Run All (Commit)". Results are checkpointed after every point to
        icss_r1_results_part6.json (+ log icss_r1_log_part6.txt).

  E2H  CFO estimation + Doppler-rate drift with the STANDARD frame (explicit 8-symbol header; payload symbol l
       at (16.25 + l) Ts after the preamble-centre estimate; 7*ceil((8D+16-4SF+28)/(4 beta)) coded symbols):
       no rate compensation (SF7, SF10) and ephemeris pre-compensation errors (SF10-SF12)
  VH   packet-level validation of the PER model with the same standard frame (uncoded and coded)
  L    low-SNR extension of all SER tables down to the zero-SNR limit 1 - 1/(K N)
"""
import json, math, os, sys, time, zlib
import numpy as np
import torch

# ----------------------------------------------------------------------------- settings
PART = 6
OUT = "icss_r1_results_part6.json"
LOG = "icss_r1_log_part6.txt"
TIME_LIMIT_H = float(os.environ.get("ICSS_HOURS", "11.3"))  # Kaggle GPU sessions stop at 12 h
TARGET = 1e-3
MIN_ERR = 200
MAX_SYM = 4_000_000
QUICK = os.environ.get("ICSS_QUICK", "0") == "1"           # tiny smoke test (CPU)
if QUICK:
    MIN_ERR, MAX_SYM = 30, 60_000
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T0 = time.time()
BW = 125e3
DOPPLER_RATE = -340.0  # Hz/s: worst-case LEO Doppler rate at 868 MHz, 500 km, overhead pass

# ----------------------------------------------------------------------------- schemes
def P(s):
    return [[int(c) for c in w] for w in s.split()]

I8 = [list(range(8))]; PS8 = [[0, 2, 4, 6, 1, 3, 5, 7]]
I4 = [[0, 1, 2, 3]]; QS = [[0, 2, 1, 3]]
LC32 = P("01234567 50142637 13054672 31674502 37204651 50631742 62310475 04625731 06472351 51760423 15472603 34712506 25413076 45107236 41730265 60275413 60451723 27650341 75624310 23615740 62135047 30512467 63741520 06327514 70615234 61304752 51327640 21043765 54607132 03617452 16025473 70534216")
EICS = P("01234567 64037521 41627305 65230417 41673025 31726045 36450721 43276150 70461325 47361025 74365102 53271064 61327405 52406137 26134705 52047613 01275346 10536742 56713024 14052376 10542637 45016732 46510732 75126430 60524173 56037142 27605431 21354607 51346270 35462710 41026753 20563741")
PGL32 = P("01234567 67451032 01547623 36457120 65073412 60172534 23147560 20135647 36170245 73412650 76230154 56023147 14370562 23604157 20364571 47035162 40721563 02637145 41265073 35706142 41572360 35014627 62735014 26034715 76421305 02746531 73620541 51743062 31652047 50427631 63021754 76315042")
SPGL16 = P("01234567 56023147 23604157 23147560 35014627 02637145 36457120 14370562 36170245 50427631 62735014 51743062 73412650 74261530 17546302 65073412")
OPT4 = P("01234567 02475316 03762154 03621475")
OPT8 = P("01234567 02513764 04176235 05461372 03742516 02674351 06327145 07251643")
SCHEMES = {
    "LoRa": (I8, [1]), "ICS": (I4 + QS, [1, 1]), "SSK": (I8 + I8, [1, -1]),
    "PS-ICS": (I8 + PS8, [1, 1]), "SSK-ICS": (I4 + QS + I4 + QS, [1, 1, -1, -1]),
    "SSK-PS-ICS": (I8 + PS8 + I8 + PS8, [1, 1, -1, -1]),
    "OPT-4": (OPT4, [1] * 4), "OPT-8": (OPT8, [1] * 8),
    "EICS": (EICS, [1] * 32), "LC-32": (LC32, [1] * 32),
    "PGL-32": (PGL32, [1] * 32), "SSK-PGL-16": (SPGL16 + SPGL16, [1] * 16 + [-1] * 16),
}
ALL12 = list(SCHEMES)
CORE = ["LoRa", "PS-ICS", "SSK-PS-ICS", "LC-32", "EICS", "PGL-32", "SSK-PGL-16"]
# ideal-AWGN engine values (Eb/N0 dB @ SER 1e-3) from the analytic engine -- sanity reference
REF = {7: {"LoRa": 4.84, "ICS": 4.75, "SSK": 4.51, "PS-ICS": 4.58, "SSK-ICS": 4.43, "SSK-PS-ICS": 4.32,
           "OPT-4": 4.34, "OPT-8": 4.14, "EICS": 4.43, "LC-32": 3.88, "PGL-32": 3.82, "SSK-PGL-16": 3.80},
       10: {"LoRa": 3.97, "ICS": 3.81, "SSK": 3.69, "PS-ICS": 3.75, "SSK-ICS": 3.59, "SSK-PS-ICS": 3.54,
            "OPT-4": 3.56, "OPT-8": 3.40, "EICS": 3.56, "LC-32": 3.17, "PGL-32": 3.14, "SSK-PGL-16": 3.13},
       11: {"LoRa": 3.72, "PS-ICS": 3.57, "SSK-PS-ICS": 3.41, "LC-32": 3.05, "PGL-32": 3.00, "SSK-PGL-16": 3.01},
       9: {"LoRa": 4.20, "PS-ICS": 3.98, "SSK-PS-ICS": 3.76, "PGL-32": 3.32, "SSK-PGL-16": 3.30},
       12: {"LoRa": 3.55, "PS-ICS": 3.43, "SSK-PS-ICS": 3.22, "LC-32": 2.90, "PGL-32": 2.85, "SSK-PGL-16": 2.88,
            "ICS": 3.50, "SSK": 3.30, "SSK-ICS": 3.25},
       8: {"LoRa": 4.50, "PS-ICS": 4.28, "SSK-PS-ICS": 4.05, "PGL-32": 3.55}}

# ----------------------------------------------------------------------------- utilities
def log(*a):
    s = "[%7.1f min] " % ((time.time() - T0) / 60) + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, "a") as f:
        f.write(s + "\n")

RES = json.load(open(OUT)) if os.path.exists(OUT) else {}
RES.setdefault("_meta", {})
RES["_meta"].update({"device": str(DEV), "torch": torch.__version__, "target_ser": TARGET,
                     "min_err": MIN_ERR, "max_sym": MAX_SYM, "doppler_rate_hz_s": DOPPLER_RATE,
                     "gpu": torch.cuda.get_device_name(0) if DEV.type == "cuda" else "cpu"})

def save():
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(RES, f, indent=1)
    os.replace(tmp, OUT)

def time_left():
    return TIME_LIMIT_H * 3600 - (time.time() - T0)

def kappa_of(SF, rate=DOPPLER_RATE):
    T = 2**SF / BW
    return rate * T * T          # change of the CFO over one symbol, in bins

class Codebook:
    """Index tables for one scheme at one SF (1 sample per chip)."""
    def __init__(self, name, SF):
        perms, dirs = SCHEMES[name]
        self.name, self.SF, self.N = name, SF, 2**SF
        N = self.N; B = len(perms[0]); Q = N // B; self.K = len(perms); self.B = B
        n = np.arange(N)
        fidx = np.stack([np.asarray(p)[n // Q] * Q + n % Q for p in perms])          # tx gather
        ridx = np.stack([np.argsort(f) for f in fidx])                                 # rx de-interleave
        self.fidx = torch.tensor(fidx, device=DEV)
        self.ridx = torch.tensor(ridx, device=DEV)
        self.dirs = torch.tensor(dirs, device=DEV)
        nn = torch.arange(N, device=DEV, dtype=torch.float64)
        up = torch.exp(1j * math.pi * nn**2 / N).to(torch.complex64)
        self.ch = torch.stack([up, up.conj()])                                        # 0: up, 1: down
        self.dsel = (self.dirs == -1).long()
        self.cref = self.ch[self.dsel].conj()                                         # (K,N)
        self.n = nn
        self.beta = SF + math.log2(self.K)
        self.chunk = max(1, min(self.K, int(2**27 // (N * 4096))))

    def tx(self, k, i):
        """k,i: (bs,) long -> (bs,N) complex64 noiseless symbols."""
        N = self.N
        ph = 2 * math.pi * (k[:, None].double() * self.n[None, :] / N)
        base = self.ch[self.dsel[i]] * torch.exp(1j * ph).to(torch.complex64)
        return torch.gather(base, 1, self.fidx[i])

    def detect(self, y):
        """y: (bs,N) -> (k_hat, i_hat) by the K-branch de-interleave / de-chirp / FFT detector."""
        bs = y.shape[0]; best = torch.full((bs,), -1.0, device=DEV)
        kh = torch.zeros(bs, dtype=torch.long, device=DEV); ih = torch.zeros_like(kh)
        for j0 in range(0, self.K, self.chunk):
            j1 = min(self.K, j0 + self.chunk)
            d = y[:, self.ridx[j0:j1]] * self.cref[None, j0:j1]
            Z = torch.fft.fft(d, dim=-1).abs()
            m, a = Z.reshape(bs, -1).max(dim=1)
            upd = m > best
            best = torch.where(upd, m, best)
            kh = torch.where(upd, a % self.N, kh); ih = torch.where(upd, a // self.N + j0, ih)
        return kh, ih

def batch_size(N, K):
    bs = int(2**25 // (N * min(K, 8)))
    return max(64, min(bs, 16384))

def cnoise(shape, std, gen):
    re = torch.randn(shape, device=DEV, generator=gen); im = torch.randn(shape, device=DEV, generator=gen)
    return (std / math.sqrt(2)) * torch.complex(re, im)

# ----------------------------------------------------------------------------- simulators
def sim_1x(cb, ebn0_db, nsym_max, gen, eps=0.0, kappa=0.0, pn_lw=0.0):
    """AWGN + residual CFO eps (bins) + intra-symbol drift kappa +
    Wiener phase noise of linewidth pn_lw (Hz). Returns (errors, symbols)."""
    N, K = cb.N, cb.K
    gs = cb.beta * 10**(ebn0_db / 10); sig = math.sqrt(N / gs)
    bs = batch_size(N, K); err = 0; done = 0
    n = cb.n
    while done < nsym_max and err < MIN_ERR:
        k = torch.randint(0, N, (bs,), device=DEV, generator=gen)
        i = torch.randint(0, K, (bs,), device=DEV, generator=gen)
        x = cb.tx(k, i)
        e = torch.full((bs, 1), float(eps), device=DEV, dtype=torch.float64)
        if eps != 0.0 or kappa != 0.0:
            ph = 2 * math.pi * (e * n[None, :] / N + kappa * n[None, :]**2 / (2 * N * N))
            x = x * torch.exp(1j * ph).to(torch.complex64)
        if pn_lw > 0:
            v = 2 * math.pi * pn_lw / BW
            dphi = torch.randn((bs, N), device=DEV, generator=gen, dtype=torch.float64) * math.sqrt(v)
            x = x * torch.exp(1j * torch.cumsum(dphi, 1)).to(torch.complex64)
        y = x + cnoise((bs, N), sig, gen)
        kh, ih = cb.detect(y)
        err += int(((kh != k) | (ih != i)).sum()); done += bs
    return err, done

def required(name, SF, fn, start, tag, step=0.5, hi_cap=18.0):
    """Find Eb/N0 (dB) at SER=TARGET for fn(ebn0)->(err,n). Log-linear interpolation."""
    if tag in RES:
        return RES[tag]
    if time_left() < 300:
        return None
    pts = {}
    def ev(s):
        s = round(s, 3)
        if s not in pts:
            e, n = fn(s); pts[s] = (e, n)
        e, n = pts[s]
        return max(e, 0.5) / n
    s = start; p = ev(s)
    if p < TARGET:
        while p < TARGET and s > start - 6:
            s -= step; p = ev(s)
        lo, hi = s, s + step
    else:
        while p >= TARGET and s < start + hi_cap:
            s += step; p = ev(s)
        lo, hi = s - step, s
    plo, phi = ev(lo), ev(hi)
    while hi - lo > 0.51 and plo >= TARGET > phi:                              # refine coarse brackets
        mid = (lo + hi) / 2; pm = ev(mid)
        if pm >= TARGET: lo, plo = mid, pm
        else: hi, phi = mid, pm
    if not (plo >= TARGET > phi):
        val = None
    else:
        a = (math.log10(TARGET) - math.log10(plo)) / (math.log10(phi) - math.log10(plo))
        val = lo + a * (hi - lo)
    out = {"scheme": name, "SF": SF, "req_ebn0_db": None if val is None else round(val, 3),
           "points": {str(k): [v[0], v[1]] for k, v in sorted(pts.items())}}
    RES[tag] = out; save()
    log(tag, "->", out["req_ebn0_db"], " (%d SNR points)" % len(pts))
    return out

def gen_for(tag):
    g = torch.Generator(device=DEV); g.manual_seed(zlib.crc32(tag.encode()) % (2**31))
    return g


# ----------------------------------------------------------------------------- E2 : CFO estimation from the preamble
def preamble_estimate(N, P, ebn0_db_scheme_beta, gen, kappa, Np=8):
    """P packets: true CFO eps0 ~ U(-0.5,0.5) bins (integer part assumed resolved by the sync/down-chirps),
    intra-preamble drift kappa (bins/symbol). Returns (CFO at the preamble middle, its estimate), (P,) float64.
    Estimator: coarse = 4x zero-padded FFT peak of the non-coherent sum over the Np de-chirped up-chirps;
    fine = phase of sum_m Y_{m+1} Y_m^* at the coarse bin, unwrapped around the coarse value."""
    beta = ebn0_db_scheme_beta[1]; gs = beta * 10**(ebn0_db_scheme_beta[0] / 10); sig = math.sqrt(N / gs)
    nn = torch.arange(N, device=DEV, dtype=torch.float64)
    eps0 = torch.rand(P, device=DEV, generator=gen, dtype=torch.float64) - 0.5
    m = torch.arange(Np, device=DEV, dtype=torch.float64)
    em = eps0[:, None] + kappa * m[None, :]                                   # (P,Np) CFO at symbol start
    phi0 = 2 * math.pi * torch.rand(P, 1, device=DEV, generator=gen, dtype=torch.float64)
    inc = 2 * math.pi * (em + kappa / 2)                                      # phase advance per symbol
    phim = phi0 + torch.cat([torch.zeros(P, 1, device=DEV, dtype=torch.float64), torch.cumsum(inc, 1)[:, :-1]], 1)
    ph = phim[:, :, None] + 2 * math.pi * (em[:, :, None] * nn / N + kappa * nn**2 / (2 * N * N))
    r = torch.exp(1j * ph).to(torch.complex64)                               # already de-chirped preamble
    r = r + cnoise((P, Np, N), sig, gen)
    Z = torch.fft.fft(r, n=4 * N, dim=-1)
    pw = (Z.abs()**2).sum(1)
    a = pw.argmax(1).double(); a = torch.where(a >= 2 * N, a - 4 * N, a)
    coarse = a / 4.0
    kbin = torch.round(coarse)
    w = torch.exp(-2j * math.pi * kbin[:, None] * nn[None, :] / N).to(torch.complex64)
    Y = (r * w[:, None, :]).sum(-1)                                           # (P,Np)
    fine = torch.angle((Y[:, 1:] * Y[:, :-1].conj()).sum(1)).double() / (2 * math.pi)
    est = fine + torch.round(coarse - fine)                                   # unwrap around coarse
    mid = eps0 + kappa * Np / 2                                               # CFO at the preamble centre (t = 4 Ts)
    return mid, est                                                           # (Rx does not know kappa)

def n_payload_coded(SF, beta, D):
    """Coded payload symbols after the explicit header (identical to system.py, Section VI-A):
    the 8-symbol header block (CR 4/8) carries 4SF-28 payload bits; the rest is Hamming(7,4) coded in
    whole 7-symbol blocks of 4*beta bits."""
    R = max(8 * D + 16 - (4 * SF - 28), 0)
    return 7 * int(math.ceil(R / (4 * beta)))

OFF_REL = 16.25   # payload symbol l starts (16.25 + l) Ts after the preamble centre (8.25 preamble remainder + 8 header)

def run_cfo_est(SFS=(7, 10), MODES=("track", "notrack"), NAMES=None, D=20):
    for SF in SFS:
        kap = kappa_of(SF)
        for nm in (NAMES or CORE):
            cb = Codebook(nm, SF)
            Ns = n_payload_coded(SF, cb.beta, D)
            for mode in MODES:
                tag = "E2H|SF%d|%s|%s" % (SF, nm, mode)
                if tag in RES or time_left() < 600:
                    continue
                g = gen_for(tag); stats = {"res": []}
                fr = 1.0 if mode == "notrack" else (float(mode[3:]) / 100.0 if mode.startswith("eph") else 0.0)
                def fn(s):
                    N = cb.N; K = cb.K; bs = batch_size(N, K); Pk = max(1, bs // Ns)
                    err = 0; done = 0
                    while done < MAX_SYM and err < MIN_ERR:
                        # the preamble sees the residual rate left after pre-compensation (fr*kappa)
                        e0, eh = preamble_estimate(N, Pk, (s, cb.beta), g, fr * kap if mode != "track" else kap)
                        mpos = torch.arange(Ns, device=DEV, dtype=torch.float64)
                        if mode == "track":       # ideal drift tracking: only the estimation error remains
                            res = (e0 - eh)[:, None].expand(Pk, Ns)
                            kk = kap
                        else:                     # frozen estimate; residual rate fr*kappa drifts over header + payload
                            res = (e0 - eh)[:, None] + fr * kap * (OFF_REL + mpos[None, :])
                            kk = fr * kap
                        if len(stats["res"]) < 20000:
                            stats["res"].extend((e0 - eh).cpu().numpy().tolist()[:2000])
                        e, n = sim_1x_vec(cb, s, res.reshape(-1), g, kappa=kk)
                        err += e; done += n
                    return err, done
                out = required(nm, SF, fn, round((REF.get(SF, {}).get(nm, 3.0) + 0.5) * 2) / 2, tag, hi_cap=24.0)
                if out is not None:
                    r = np.asarray(stats["res"])
                    out.update({"Ns": Ns, "D": D, "kappa": kap, "rate_fraction": fr, "frame": "explicit header, off 16.25",
                                "res_std_bins": float(r.std()) if r.size else None,
                                "res_p99_abs": float(np.percentile(np.abs(r), 99)) if r.size else None,
                                "res_outlier_rate_gt0.25": float(np.mean(np.abs(r) > 0.25)) if r.size else None})
                    save()

def sim_1x_vec(cb, ebn0_db, e, gen, kappa=0.0):
    """One batch with a per-symbol residual CFO vector e (bins, float64 tensor)."""
    bs = e.numel(); N, K = cb.N, cb.K
    gs = cb.beta * 10**(ebn0_db / 10); sig = math.sqrt(N / gs); n = cb.n
    k = torch.randint(0, N, (bs,), device=DEV, generator=gen)
    i = torch.randint(0, K, (bs,), device=DEV, generator=gen)
    x = cb.tx(k, i)
    ph = 2 * math.pi * (e[:, None] * n[None, :] / N + kappa * n[None, :]**2 / (2 * N * N))
    y = x * torch.exp(1j * ph).to(torch.complex64) + cnoise((bs, N), sig, gen)
    kh, ih = cb.detect(y)
    return int(((kh != k) | (ih != i)).sum()), bs

# ----------------------------------------------------------------------------- T : SER tables
EPS_GRID = [0.0, -0.1, -0.2, -0.3, -0.4, -0.45, -0.5, -0.55, -0.6, -0.7, -0.8]
RATE_MAX = -400.0                       # Hz/s, covers 400-1200 km LEO at 868 MHz (eta = 1)
TAB_MIN_ERR = 100 if not QUICK else 20
TAB_MAX_SYM = 1_000_000 if not QUICK else 20_000
TAB_FLOOR = 1e-6

def ser_point(cb, ebn0, eps, kap, gen):
    N, K = cb.N, cb.K
    gs = cb.beta * 10**(ebn0 / 10); sig = math.sqrt(N / gs)
    bs = batch_size(N, K); err = 0; done = 0; n = cb.n
    ph = torch.exp(1j * 2 * math.pi * (eps * n / N + kap * n**2 / (2 * N * N))).to(torch.complex64)[None, :]
    while done < TAB_MAX_SYM and err < TAB_MIN_ERR:
        k = torch.randint(0, N, (bs,), device=DEV, generator=gen)
        i = torch.randint(0, K, (bs,), device=DEV, generator=gen)
        y = cb.tx(k, i) * ph + cnoise((bs, N), sig, gen)
        kh, ih = cb.detect(y)
        err += int(((kh != k) | (ih != i)).sum()); done += bs
    return err, done

# ----------------------------------------------------------------------------- L : low-SNR extension of the SER tables
# The part-4 tables start at Eb/N0 = ref - 4 dB (SER ~ 0.25). Here every row is extended downwards in 1 dB
# steps until the SER reaches 98 % of its zero-SNR limit 1 - 1/(K N), so that the fading quadrature never
# meets an artificial jump to SER = 1.
LOW_MIN_ERR = 400
def run_lowtab(SF, nm):
    tag = "L|SF%d|%s" % (SF, nm)
    if tag in RES and RES[tag].get("complete"):
        return
    cb = Codebook(nm, SF); g = gen_for(tag)
    k1 = round(kappa_of(SF, RATE_MAX), 5)
    tab = RES.get(tag, {"scheme": nm, "SF": SF, "beta": cb.beta, "rows": {}})
    ref = REF.get(SF, {}).get(nm, 4.0 - 0.25 * (SF - 7))
    lim = 1.0 - 1.0 / (cb.K * cb.N)
    for kap in (0.0, k1):
        for eps in EPS_GRID:
            key = "%.2f|%.5f" % (eps, kap)
            if key in tab["rows"]:
                continue
            if time_left() < 600:
                RES[tag] = tab; save(); return
            pts = []; x = ref - 4.5
            while x > ref - 30:
                err = 0; done = 0
                N, K = cb.N, cb.K; gs = cb.beta * 10**(x / 10); sig = math.sqrt(N / gs); n = cb.n
                ph = torch.exp(1j * 2 * math.pi * (eps * n / N + kap * n**2 / (2 * N * N))).to(torch.complex64)[None, :]
                bs = batch_size(N, K)
                while err < LOW_MIN_ERR and done < 200_000:
                    k = torch.randint(0, N, (bs,), device=DEV, generator=g); i = torch.randint(0, K, (bs,), device=DEV, generator=g)
                    y = cb.tx(k, i) * ph + cnoise((bs, N), sig, g); kh, ih = cb.detect(y)
                    err += int(((kh != k) | (ih != i)).sum()); done += bs
                pts.append([round(x, 2), err, done])
                if err / done >= 0.98 * lim:
                    break
                x -= 1.0
            tab["rows"][key] = pts
            RES[tag] = tab; save()
        log(tag, "kappa %.5f done" % kap)
    tab["complete"] = True; RES[tag] = tab; save()

# ----------------------------------------------------------------------------- V : packet-level validation, standard frame
SR = {"FHS": (0.063, 0.739, 8.97e-4), "AS": (0.126, 10.1, 0.835), "ILS": (0.158, 19.4, 1.29)}
def sr_norm(b, m, Om):
    p = 2 * b + Om; return b / p, m, Om / p

def n_payload(SF, beta, D, coded):
    R = max(8 * D + 16 - (4 * SF - 28), 0)
    return 7 * int(math.ceil(R / (4 * beta))) if coded else int(math.ceil(R / beta))

def packet_mc(nm, SF, D, snr_db, state, fres, coded=False, npkt=2000, seed=0):
    """PER with the standard frame (explicit header): payload symbol l at (16.25 + l) Ts after the CFO
    estimate (ideal estimate, frozen), one normalised SR gain per packet, residual Doppler rate fres (Hz/s).
    Uncoded: success iff no symbol error. Coded: success iff every 7-symbol Hamming block has <= 1 symbol error
    (the decoding rule of the PER model)."""
    cb = Codebook(nm, SF); N, K = cb.N, cb.K
    L = n_payload(SF, cb.beta, D, coded); Ts = N / BW
    b, m, Om = sr_norm(*SR[state])
    g = torch.Generator(device=DEV); g.manual_seed(seed); gnp = np.random.default_rng(seed)
    l = torch.arange(L, device=DEV, dtype=torch.float64)
    eps_l = fres * (OFF_REL + l) * Ts * N / BW; kap = fres * N * N / BW**2
    n = cb.n
    ph = torch.exp(1j * 2 * math.pi * (eps_l[:, None] * n[None, :] / N + kap * n[None, :]**2 / (2 * N * N))).to(torch.complex64)
    sig = math.sqrt(10**(-snr_db / 10))
    P = max(1, batch_size(N, K) // L); fails = 0; done = 0
    while done < npkt:
        Pk = min(P, npkt - done)
        Z2 = gnp.gamma(m, Om / m, Pk)
        h = np.sqrt(Z2) * np.exp(1j * gnp.uniform(0, 2 * np.pi, Pk)) + np.sqrt(b) * (gnp.standard_normal(Pk) + 1j * gnp.standard_normal(Pk))
        h = torch.tensor(h, dtype=torch.complex64, device=DEV)
        k = torch.randint(0, N, (Pk * L,), device=DEV, generator=g)
        i = torch.randint(0, K, (Pk * L,), device=DEV, generator=g)
        x = cb.tx(k, i).view(Pk, L, N) * ph[None] * h[:, None, None]
        y = (x + cnoise((Pk, L, N), sig, g)).view(Pk * L, N)
        kh, ih = cb.detect(y)
        e = ((kh != k) | (ih != i)).view(Pk, L)
        if coded:
            bad = (e.view(Pk, L // 7, 7).sum(-1) >= 2).any(1)
        else:
            bad = e.any(1)
        fails += int(bad.sum()); done += Pk
    return fails / npkt

VAL = [  # (scheme, SF, D, snr_db, state, fres, coded)
    ("SSK-PS-ICS", 10, 20, -13.0, "AS", -0.05 * 279, False), ("SSK-PS-ICS", 10, 20, -15.0, "ILS", -279.0, False),
    ("LC-32", 10, 20, -14.0, "AS", -0.05 * 279, False), ("LC-32", 10, 51, -12.0, "AS", -279.0, False),
    ("EICS", 10, 20, -14.0, "ILS", -0.05 * 279, False), ("PGL-32", 10, 20, -14.0, "AS", -0.05 * 279, False),
    ("PGL-32", 10, 51, -12.0, "AS", -279.0, False), ("PGL-32", 10, 20, -16.0, "ILS", -279.0, False),
    ("LoRa", 10, 20, -14.0, "AS", -0.05 * 279, False), ("LoRa", 10, 51, -12.0, "AS", -279.0, False),
    ("SSK-PGL-16", 10, 20, -14.0, "AS", -0.05 * 279, False), ("PGL-32", 12, 20, -21.0, "AS", -0.05 * 279, False),
    ("LoRa", 12, 20, -21.0, "AS", -0.05 * 279, False), ("PGL-32", 10, 20, -8.0, "FHS", -0.05 * 279, False),
    ("LoRa", 10, 20, -8.0, "FHS", -0.05 * 279, False),
    # coded (Hamming block rule) and low-SNR points that exercise the deep-fade part of the tables
    ("LoRa", 10, 51, -16.0, "AS", -0.05 * 279, True), ("PGL-32", 10, 51, -16.0, "AS", -0.05 * 279, True),
    ("SSK-PS-ICS", 10, 20, -16.0, "ILS", -0.05 * 279, True), ("PGL-32", 7, 20, -8.0, "AS", -0.05 * 279, False),
    ("LoRa", 7, 20, -8.0, "AS", -0.05 * 279, False), ("PGL-32", 12, 51, -22.0, "FHS", -0.05 * 279, True),
    ("LoRa", 12, 51, -22.0, "FHS", -0.05 * 279, True),
]

def run_validation():
    for (nm, SF, D, snr, st, fr, cd) in VAL:
        tag = "VH|%s|SF%d|D%d|snr%.1f|%s|fres%.2f|%s" % (nm, SF, D, snr, st, fr, "coded" if cd else "uncoded")
        if tag in RES or time_left() < 600:
            continue
        p = packet_mc(nm, SF, D, snr, st, fr, coded=cd, npkt=2000 if not QUICK else 100)
        RES[tag] = {"scheme": nm, "SF": SF, "D": D, "snr_db": snr, "state": st, "fres": fr, "coded": cd,
                    "per": p, "npkt": 2000, "frame": "explicit header, off 16.25"}
        save(); log(tag, "PER = %.4f" % p)

# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    log("device", DEV, RES["_meta"]["gpu"], "time limit %.1f h" % TIME_LIMIT_H, "QUICK" if QUICK else "")
    if QUICK:
        run_lowtab(7, "LoRa")
        print(packet_mc("PGL-32", 7, 20, -5.0, "AS", -14.0, npkt=50), packet_mc("LoRa", 7, 20, -5.0, "AS", -14.0, coded=True, npkt=50))
        run_cfo_est(SFS=(7,), MODES=("notrack",), NAMES=["LoRa"]); sys.exit()
    # 1) Doppler-rate experiments with the standard frame (Table V, Fig. 6(b))
    run_cfo_est(SFS=(7, 10), MODES=("notrack",))
    run_cfo_est(SFS=(10,), MODES=("eph5", "eph10", "eph15", "eph25"), NAMES=["LoRa", "PS-ICS", "SSK-PS-ICS", "LC-32", "PGL-32", "SSK-PGL-16"])
    run_cfo_est(SFS=(11,), MODES=("eph2", "eph3", "eph5", "eph10"), NAMES=["LoRa", "PS-ICS", "SSK-PS-ICS", "LC-32", "PGL-32", "SSK-PGL-16"])
    run_cfo_est(SFS=(12,), MODES=("eph0.5", "eph1", "eph1.5", "eph2", "eph3", "eph5"), NAMES=["LoRa", "PS-ICS", "SSK-PS-ICS", "LC-32", "PGL-32", "SSK-PGL-16"])
    # 2) packet-level validation with the standard frame
    run_validation()
    # 3) low-SNR extension of every SER table used by the pass evaluation
    ALLS = ["LoRa", "ICS", "SSK", "PS-ICS", "SSK-ICS", "SSK-PS-ICS", "OPT-4", "OPT-8", "EICS", "LC-32", "PGL-32", "SSK-PGL-16"]
    for nm in ALLS:
        run_lowtab(10, nm)
    for nm in ["LoRa", "ICS", "SSK", "PS-ICS", "SSK-ICS", "SSK-PS-ICS", "PGL-32", "SSK-PGL-16"]:
        run_lowtab(12, nm)
    for SF in (9, 11, 8, 7):
        for nm in ["LoRa", "PS-ICS", "SSK-PS-ICS", "PGL-32"]:
            run_lowtab(SF, nm)
    RES["_meta"]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); RES["_meta"]["minutes"] = (time.time() - T0) / 60
    save(); log("DONE")
