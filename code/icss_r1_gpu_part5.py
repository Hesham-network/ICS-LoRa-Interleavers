# -*- coding: utf-8 -*-
"""
ICS-LoRa GPU part 5 -- BER with the stated bit mapping (Gray frequency bits, natural pattern bits),
IQ imbalance (image rejection ratio), and the high-SNR Rayleigh difference per bit of the new sets.

ICS-LoRa -- impaired-receiver Monte Carlo (single self-contained script, GPU / Kaggle).

Paper : Correlation-Guided Interleaver Design for Multi-Bit Interleaved Chirp Spreading LoRa
Needs : python3, numpy, scipy, torch (all pre-installed on Kaggle / Colab). No data download.
Run   : Kaggle -> GPU T4/P100 -> "Save & Run All (Commit)".  Results are checkpointed after every
        point to  icss_r1_results.json  (+ a running log  icss_r1_log.txt), so even a run that hits
        the time limit returns everything finished so far.

Experiments (run in this priority order; each one is resumable from the JSON):
  E1  SF7 : required Eb/N0 @ SER 1e-3 vs residual CFO eps (bins), 12 schemes          [Fig. 7 / R-CFO]
  E2  CFO *estimation* from the LoRa preamble (8 up-chirps), residual statistics and the
      resulting required Eb/N0 with (a) drift tracked, (b) no tracking under LEO Doppler rate
  E3  SF10: eps x Doppler-rate (kappa) grid, 12 schemes
  E4  125 kHz receive filter (Kaiser FIR, 62.5 kHz cut-off) vs ideal, SF7/9/10, + timing offset
  E5  SF9/SF11/SF12 with the LEO Doppler rate (best-SF comparison)
  E6  Wiener phase noise
Every point reports the required Eb/N0 by log-linear interpolation between two MC SNR points that
bracket the target, each with >= MIN_ERR errors (or MAX_SYM symbols).
"""
import json, math, os, sys, time, zlib
import numpy as np
import torch

# ----------------------------------------------------------------------------- settings
PART = 5
OUT = "icss_r1_results_part5.json"
LOG = "icss_r1_log_part5.txt"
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



# ----------------------------------------------------------------------------- P5
def gray(x): return x ^ (x >> 1)
def popc(x):
    c = torch.zeros_like(x)
    for b in range(18): c += (x >> b) & 1
    return c

def sim_ber(cb, ebn0, nmax, gen, nu=0.0, minerr=300, rayleigh=False):
    """Returns BER, SER. nu: IQ-imbalance image amplitude (y = x + nu*conj(x)); rayleigh: one CN(0,1) gain per symbol."""
    N, K = cb.N, cb.K; gs = cb.beta * 10**(ebn0 / 10); sig = math.sqrt(N / gs)
    bs = batch_size(N, K); be = 0; se = 0; done = 0
    while done < nmax and (be < minerr if not rayleigh else se < minerr):
        k = torch.randint(0, N, (bs,), device=DEV, generator=gen); i = torch.randint(0, K, (bs,), device=DEV, generator=gen)
        x = cb.tx(k, i)
        if nu: x = x + nu * x.conj()
        if rayleigh: x = x * cnoise((bs, 1), 1.0, gen)
        y = x + cnoise((bs, N), sig, gen)
        kh, ih = cb.detect(y)
        be += int((popc(gray(k) ^ gray(kh)) + popc(i ^ ih)).sum()); se += int(((kh != k) | (ih != i)).sum()); done += bs
    return be / (done * cb.beta), se / done, be, se, done

def req(fn, start, target, step=0.5):
    pts = {}
    def ev(s):
        s = round(s, 3)
        if s not in pts: pts[s] = fn(s)
        return max(pts[s], 1e-12)
    s = start; p = ev(s)
    if p < target:
        while p < target and s > start - 8: s -= step; p = ev(s)
        lo, hi = s, s + step
    else:
        while p >= target and s < start + 16: s += step; p = ev(s)
        lo, hi = s - step, s
    pl, ph = ev(lo), ev(hi)
    if not (pl >= target > ph): return None, {str(k): v for k, v in pts.items()}
    return lo + (math.log10(target) - math.log10(pl)) / (math.log10(ph) - math.log10(pl)) * (hi - lo), {str(k): v for k, v in pts.items()}

NAMES = ["LoRa", "ICS", "SSK", "PS-ICS", "SSK-ICS", "SSK-PS-ICS", "OPT-4", "OPT-8", "EICS", "LC-32", "PGL-32", "SSK-PGL-16"]
def run_ber():
    for SF in (7, 10):
        for tg, nmax in ((1e-3, 4_000_000), (1e-4, 8_000_000), (1e-5, 40_000_000)):
            for nm in NAMES:
                tag = "BER|SF%d|%s|%g" % (SF, nm, tg)
                if tag in RES or time_left() < 900: continue
                cb = Codebook(nm, SF); g = gen_for(tag)
                st = REF[SF][nm] - 0.4 + {1e-3: 0.0, 1e-4: 0.9, 1e-5: 1.7}[tg]
                v, pts = req(lambda s: sim_ber(cb, s, nmax, g, minerr=200)[0], round(st * 2) / 2, tg)
                RES[tag] = {"ebn0": v, "pts": pts}; save(); log(tag, v)

def run_iq():
    for SF in (7, 10):
        for nm in ["LoRa", "PS-ICS", "SSK", "SSK-PS-ICS", "PGL-32", "SSK-PGL-16"]:
            for irr in (40, 30, 25, 20):
                tag = "IQ|SF%d|%s|IRR%d" % (SF, nm, irr)
                if tag in RES or time_left() < 900: continue
                cb = Codebook(nm, SF); g = gen_for(tag); nu = 10**(-irr / 20)
                v, pts = req(lambda s: sim_ber(cb, s, 4_000_000, g, nu=nu, minerr=200)[1], round(REF[SF][nm] * 2) / 2, 1e-3)
                RES[tag] = {"ebn0": v, "pts": pts}; save(); log(tag, v)

def run_rayleigh():
    """High-SNR single-branch Rayleigh: SER at Es/N0 = 30 dB, about 6000 errors per point (Fig. 6(b) of the paper)."""
    for SF in (7, 10):
        for nm in NAMES:
            tag = "RAY|SF%d|%s" % (SF, nm)
            if tag in RES or time_left() < 900: continue
            cb = Codebook(nm, SF); g = gen_for(tag)
            eb = 30.0 - 10 * math.log10(cb.beta)
            ber, ser, be, se, n = sim_ber(cb, eb, 60_000_000, g, minerr=6000, rayleigh=True)
            RES[tag] = {"ser": ser, "errors": se, "n": n, "esn0_db": 30.0}; save(); log(tag, ser, se, n)

if __name__ == "__main__":
    log("device", DEV, RES["_meta"]["gpu"], "time limit %.1f h" % TIME_LIMIT_H)
    run_iq(); run_ber(); run_rayleigh()
    RES["_meta"]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); RES["_meta"]["minutes"] = (time.time() - T0) / 60
    save(); log("DONE")
