"""Phase 3c: coded static-link comparison (Table VII) with the standard frame.

Three energy conventions, all for Hamming(7,4) with whole-block decoding rule (at most one symbol error per block):
  frame : standard frame, whole blocks. Energy of the complete frame (12.25 preamble + 8 header + 7 nb payload
          symbols) per delivered payload bit (8D; the CRC counts as overhead). nb = ceil(R/(4 beta)),
          R = 8D + 16 - (4SF - 28) bits left after the header block. Same frame as the pass evaluation.
  avg   : 'frame' averaged (in dB) over D = 10..60 bytes (finite-payload average; padding is reduced, not removed).
  ideal : padding-free payload-only reference: nb = R/(4 beta) (fractional), energy per coded information bit
          7 Es/(4 beta); preamble and header energy excluded. Not realizable; it isolates modulation + coding.
Targets: PER 1e-3 in AWGN, PER 0.1 in the (normalized) AS state with one SR gain per packet.
Usage: python3 phase3c.py <part4.json> [<part6.json>]  ->  work/phase3c.json
"""
import json, math, sys, os
import numpy as np
from scipy import optimize
import system as S

WORK = os.environ.get("ICSS_WORK", "work")
T = S.load_tables(sys.argv[1] if len(sys.argv) > 1 else os.path.join(WORK, "gpu_results_part4.json"),
                  sys.argv[2] if len(sys.argv) > 2 else None)
ALL = ["LoRa", "ICS", "SSK", "PS-ICS", "SSK-ICS", "SSK-PS-ICS", "OPT-4", "OPT-8", "EICS", "LC-32", "PGL-32", "SSK-PGL-16"]

def P_engine(SF, nm):
    g, p = np.load(os.path.join(WORK, f"sertab_SF{SF}_{nm}.npy"))
    lp = np.log(np.clip(p, 1e-300, 1)); sl = (lp[-1] - lp[-3]) / (g[-1] - g[-3])
    def P(x):
        x = np.atleast_1d(np.asarray(x, float))
        out = np.interp(x, g, lp); hi = x > g[-1]; out[hi] = lp[-1] + sl * (x[hi] - g[-1]); return np.exp(out)
    return P

def P_mc(SF, nm):
    tb = T[(SF, nm)]
    return lambda x: tb(np.atleast_1d(np.asarray(x, float)), 0.0, 0.0)

def per_coded_static(P, esn0, nb, ch):
    if ch == "AWGN":
        p = float(np.clip(P(esn0), 0, 1)[0]); q = 1 - p
        return -math.expm1(nb * math.log(max(q**7 + 7 * p * q**6, 1e-300)))
    w = S.sr_weights(ch, True)
    p = np.clip(P(esn0 + 10 * np.log10(S._X)), 0, 1); q = 1 - p
    blk = np.log(np.maximum(q**7 + 7 * p * q**6, 1e-300))
    return float(np.sum(w * -np.expm1(nb * blk)))

def esn0_req(P, nb, target, ch):
    h = lambda x: math.log(max(per_coded_static(P, x, nb, ch), 1e-300)) - math.log(target)
    return optimize.brentq(h, -25, 40, xtol=1e-4)

def eb(P, SF, K, D, target, ch, mode):
    beta = SF + math.log2(K); R = max(8 * D + 16 - (4 * SF - 28), 0)
    if mode == "ideal":
        nb = R / (4 * beta); es = esn0_req(P, nb, target, ch)
        return es + 10 * math.log10(7 / (4 * beta))
    nb = math.ceil(R / (4 * beta)); es = esn0_req(P, nb, target, ch)
    return es + 10 * math.log10((S.PREAMBLE + S.HEADER + 7 * nb) / (8 * D))

OUT = {}
for SF, src in ((7, "engine"), (10, "mc"), (10, "engine")):
    for nm in ALL:
        try:
            P = P_engine(SF, nm) if src == "engine" else P_mc(SF, nm)
        except (FileNotFoundError, KeyError):
            continue
        K = S.KSIZE[nm]; r = {}
        for ch, tg in (("AWGN", 1e-3), ("AS", 0.1)):
            r[f"{ch}_frame20"] = eb(P, SF, K, 20, tg, ch, "frame")
            r[f"{ch}_frame51"] = eb(P, SF, K, 51, tg, ch, "frame")
            r[f"{ch}_avg"] = float(np.mean([eb(P, SF, K, D, tg, ch, "frame") for D in range(10, 61)]))
            r[f"{ch}_ideal20"] = eb(P, SF, K, 20, tg, ch, "ideal")
        OUT[f"T7|SF{SF}|{src}|{nm}"] = r
        print(SF, src, nm, {k: round(v, 2) for k, v in r.items()}, flush=True)
json.dump(OUT, open(os.path.join(WORK, "phase3c.json"), "w"), indent=1)
