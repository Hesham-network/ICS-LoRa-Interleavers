# -*- coding: utf-8 -*-
"""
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
PART = 2
OUT = "icss_r1_results_part2.json"
LOG = "icss_r1_log_part2.txt"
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
       12: {"LoRa": 3.55, "PS-ICS": 3.43, "SSK-PS-ICS": 3.22, "LC-32": 2.90, "PGL-32": 2.85, "SSK-PGL-16": 2.88}}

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

# ----------------------------------------------------------------------------- E1 / E3 / E5 : CFO and Doppler rate
def run_cfo(SF, names, eps_list, kap_list, prefix):
    for kap in kap_list:
        for eps in eps_list:
            for nm in names:
                tag = "%s|SF%d|%s|eps=%.2f|kap=%.4f" % (prefix, SF, nm, eps, kap)
                if tag in RES:
                    continue
                if time_left() < 600:
                    return
                cb = Codebook(nm, SF); g = gen_for(tag)
                st = REF.get(SF, {}).get(nm, 4.0 - 0.3 * (SF - 7)) + 12 * eps**2 + 2 * abs(kap)
                stp = 0.5 if abs(eps) < 0.3 else 2.0
                required(nm, SF, lambda s: sim_1x(cb, s, MAX_SYM, g, eps=eps, kappa=kap), round(st * 2) / 2,
                         tag, step=stp, hi_cap=24.0)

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
    mid = eps0 + kappa * (Np - 1) / 2                                         # CFO the estimator targets
    return mid, est                                                           # (Rx does not know kappa)

def run_cfo_est(SFS=(7, 10), MODES=("track", "notrack"), NAMES=None):
    D = 20
    for SF in SFS:
        kap = kappa_of(SF)
        for nm in (NAMES or CORE):
            cb = Codebook(nm, SF)
            Ns = int(math.ceil((8 * D + 16) * 7 / (4 * cb.beta)))             # Hamming(7,4) payload symbols
            for mode in MODES:
                tag = "E2|SF%d|%s|%s" % (SF, nm, mode)
                if tag in RES or time_left() < 600:
                    continue
                g = gen_for(tag); stats = {"res": []}
                off = 8 + 4.25                                                # preamble + sync + 2.25 down-chirps
                def fn(s):
                    N = cb.N; K = cb.K; bs = batch_size(N, K); Pk = max(1, bs // Ns)
                    err = 0; done = 0
                    while done < MAX_SYM and err < MIN_ERR:
                        kp = kap * (float(mode[3:]) / 100.0) if mode.startswith("eph") else kap
                        e0, eh = preamble_estimate(N, Pk, (s, cb.beta), g, kp)
                        # Rx does not know kappa: it removes eps_hat (referred to preamble middle) only
                        mpos = torch.arange(Ns, device=DEV, dtype=torch.float64)
                        if mode == "track":       # ideal drift tracking: only the estimation error remains
                            res = (e0 - eh)[:, None].expand(Pk, Ns)
                        elif mode == "notrack":   # no tracking: Doppler-rate drift accumulates over the packet
                            res = (e0 - eh)[:, None] + kap * (off - 3.5 + mpos[None, :])
                        else:                     # "ephXX": rate pre-compensated from ephemeris with XX % error
                            fr = float(mode[3:]) / 100.0
                            res = (e0 - eh)[:, None] + fr * kap * (off - 3.5 + mpos[None, :])
                        res = res.reshape(-1)
                        if len(stats["res"]) < 20000:
                            stats["res"].extend((e0 - eh).cpu().numpy().tolist()[:2000])
                        kk = kap * (float(mode[3:]) / 100.0) if mode.startswith("eph") else kap
                        e, n = sim_1x_vec(cb, s, res, g, kappa=kk)
                        err += e; done += n
                    return err, done
                out = required(nm, SF, fn, round((REF.get(SF, {}).get(nm, 3.0) + 0.5) * 2) / 2, tag)
                if out is not None:
                    r = np.asarray(stats["res"])
                    out.update({"Ns": Ns, "kappa": kap, "res_std_bins": float(r.std()),
                                "res_p99_abs": float(np.percentile(np.abs(r), 99)),
                                "res_outlier_rate_gt0.25": float(np.mean(np.abs(r) > 0.25))})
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

# ----------------------------------------------------------------------------- E4 : receive filter + timing
_TAB = {}
def chirp_table(SF, OS):
    """(2, N, L) continuous chirps at OS samples/chip for every symbol k (up, down), phase-0 start."""
    key = (SF, OS)
    if key in _TAB:
        return _TAB[key]
    N = 2**SF; L = N * OS; t = np.arange(L) / L; out = np.empty((2, N, L), np.complex64)
    for u, row in ((1, 0), (-1, 1)):
        for k in range(N):
            f = ((k / N + t) % 1.0) - 0.5 if u == 1 else -(((t - k / N) % 1.0) - 0.5)
            ph = 2 * np.pi * np.concatenate([[0.0], np.cumsum(f[:-1])]) * N / L
            out[row, k] = np.exp(1j * ph)
    _TAB[key] = torch.tensor(out, device=DEV)
    return _TAB[key]

def fir(OS, fc):
    from scipy.signal import firwin
    h = firwin(16 * OS + 1, fc, fs=BW * OS, window=("kaiser", 7.0))
    return torch.tensor(h[::-1].copy(), dtype=torch.float32, device=DEV).view(1, 1, -1)

def sim_filter(cb, ebn0_db, nsym_max, gen, OS=8, fc=62.5e3, delta=0, ideal=False):
    """Continuous-phase stream at OS samples/chip, AWGN, Kaiser FIR (fc), sampling with an offset of
    `delta` OS-samples (timing error delta/OS chip), K-branch detector at 1 sample/chip.
    Reference detector templates: the 1x up/down chirps of the same table (k=0) decimated."""
    N, K, B = cb.N, cb.K, cb.B; L = N * OS
    tab = chirp_table(cb.SF, OS)
    perms = torch.tensor(SCHEMES[cb.name][0], device=DEV)
    gs = cb.beta * 10**(ebn0_db / 10); sig2 = N / gs
    h = None if ideal else fir(OS, fc); D = 0 if ideal else (h.shape[-1] - 1) // 2
    cb_ref = cb.ch.clone()
    cb.ch = tab[:, 0, ::OS].contiguous(); cb.cref = cb.ch[cb.dsel].conj()
    bs = max(32, batch_size(N, K) // 4); err = 0; done = 0
    seg = torch.arange(L, device=DEV).view(B, L // B)
    try:
        while done < nsym_max and err < MIN_ERR:
            S = bs + 2
            k = torch.randint(0, N, (S,), device=DEV, generator=gen)
            i = torch.randint(0, K, (S,), device=DEV, generator=gen)
            w = tab[cb.dsel[i], k]                                            # (S,L)
            idx = seg[perms[i]].reshape(S, L)
            x = torch.gather(w, 1, idx)
            a0 = torch.angle(x[:, 0]).double(); a1 = torch.angle(x[:, -1]).double()
            rot = torch.cat([torch.zeros(1, device=DEV, dtype=torch.float64), torch.cumsum(a1 - a0, 0)[:-1]])
            x = (x * torch.exp(1j * rot)[:, None].to(torch.complex64)).reshape(-1)
            if ideal:
                y = x[::OS] + cnoise((S * N,), math.sqrt(sig2), gen)
            else:
                z = x + cnoise((S * L,), math.sqrt(sig2 * OS), gen)
                zz = torch.stack([z.real, z.imag]).view(2, 1, -1)
                f = torch.nn.functional.conv1d(zz, h, padding=D).view(2, -1)
                z = torch.complex(f[0], f[1])
                st = OS * N + delta                                          # start of symbol 1 window
                y = z[st: st + bs * L: OS]
                y = torch.cat([y, torch.zeros(bs * N - y.numel(), device=DEV, dtype=y.dtype)])
                y = y.view(bs, N)
            if ideal:
                y = y.view(S, N)[1:-1]
            kh, ih = cb.detect(y)
            err += int(((kh != k[1:-1]) | (ih != i[1:-1])).sum()); done += bs
    finally:
        cb.ch = cb_ref; cb.cref = cb.ch[cb.dsel].conj()
    return err, done

def run_filter():
    FS = ["LoRa", "PS-ICS", "SSK-PS-ICS", "EICS", "LC-32", "PGL-32", "SSK-PGL-16"]
    for SF in (7, 9, 10):
        for nm in FS:
            for mode in ("ideal", "fir62.5"):
                tag = "E4|SF%d|%s|%s" % (SF, nm, mode)
                if tag in RES or time_left() < 900:
                    continue
                cb = Codebook(nm, SF); g = gen_for(tag)
                st = REF.get(SF, {}).get(nm, 3.6)
                required(nm, SF, lambda s: sim_filter(cb, s, MAX_SYM, g, ideal=(mode == "ideal")),
                         round(st * 2) / 2, tag)
    OS = 8
    for nm in ["LoRa", "PS-ICS", "SSK-PS-ICS", "PGL-32", "SSK-PGL-16"]:
        for dl in (1, 2, 4):                                                  # timing error = dl/8 chip
            tag = "E4t|SF7|%s|tau=%.3f" % (nm, dl / OS)
            if tag in RES or time_left() < 900:
                continue
            cb = Codebook(nm, 7); g = gen_for(tag)
            required(nm, 7, lambda s: sim_filter(cb, s, MAX_SYM, g, OS=OS, delta=dl),
                     round(REF[7][nm] * 2) / 2 + 0.5 * dl, tag, hi_cap=24.0)

# ----------------------------------------------------------------------------- E6 : phase noise
def run_pn():
    for SF in (7, 10):
        for lw in (100.0, 500.0, 2000.0):
            for nm in ["LoRa", "PS-ICS", "SSK-PS-ICS", "LC-32", "PGL-32", "SSK-PGL-16"]:
                tag = "E6|SF%d|%s|lw=%g" % (SF, nm, lw)
                if tag in RES or time_left() < 600:
                    continue
                cb = Codebook(nm, SF); g = gen_for(tag)
                required(nm, SF, lambda s: sim_1x(cb, s, MAX_SYM, g, pn_lw=lw), round(REF[SF][nm] * 2) / 2, tag)

# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    log("device", DEV, RES["_meta"]["gpu"], "time limit %.1f h" % TIME_LIMIT_H, "QUICK" if QUICK else "")
    if QUICK:
        run_cfo(7, ["LoRa", "PS-ICS", "PGL-32"], [0.0, -0.4], [0.0], "Q1")
        tag = "Q2"; cb = Codebook("SSK-PGL-16", 7)
        for nm in ("LoRa", "SSK-PS-ICS", "SSK-PGL-16"):
            cb = Codebook(nm, 7)
            print(nm, "filter ideal", sim_filter(cb, 4.0, 3000, gen_for("a"), ideal=True),
                  "fir", sim_filter(cb, 4.0, 3000, gen_for("b")),
                  "tau1/4", sim_filter(cb, 4.0, 3000, gen_for("c"), delta=2))
        e0, eh = preamble_estimate(128, 2000, (5.0, 7.0), gen_for("d"), kappa_of(7))
        print("cfo est std", float((e0 - eh).std()))
        sys.exit()
    # ---- PART 2 ----
    # P1: E2 with ephemeris-aided Doppler-rate pre-compensation (10 % and 25 % rate error), SF10 and SF12
    run_cfo_est(SFS=(10, 12), MODES=("eph10", "eph25"),
                NAMES=["LoRa", "PS-ICS", "SSK-PS-ICS", "LC-32", "PGL-32", "SSK-PGL-16"])
    run_cfo_est(SFS=(12,), MODES=("track",), NAMES=["LoRa", "PS-ICS", "SSK-PS-ICS", "PGL-32", "SSK-PGL-16"])
    # P2: phase noise with realistic TCXO-class Wiener linewidths (1, 5, 20 Hz)
    for SF in (7, 10, 12):
        for lw in (1.0, 5.0, 20.0):
            for nm in ["LoRa", "PS-ICS", "SSK-PS-ICS", "LC-32", "PGL-32", "SSK-PGL-16"]:
                tag = "E6b|SF%d|%s|lw=%g" % (SF, nm, lw)
                if tag in RES or time_left() < 600:
                    continue
                cb = Codebook(nm, SF); g = gen_for(tag)
                st = REF.get(SF, {}).get(nm, 3.0)
                required(nm, SF, lambda s: sim_1x(cb, s, MAX_SYM, g, pn_lw=lw), round(st * 2) / 2, tag, hi_cap=24.0)
    # P3: finer CFO grid near the half-bin cliff (SF7), 12 schemes
    run_cfo(7, ALL12, [-0.35, -0.45], [0.0], "E1b")
    RES["_meta"]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); RES["_meta"]["minutes"] = (time.time() - T0) / 60
    save(); log("DONE")
