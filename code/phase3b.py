"""Phase 3b: coded results (Table VI / VII), decision table.  -> work/phase3b.json"""
import json, math, time
import numpy as np
from scipy import optimize
import system as S

import sys
T = S.load_tables(sys.argv[1] if len(sys.argv) > 1 else "work/gpu_results_part4.json",
                  sys.argv[2] if len(sys.argv) > 2 else None)          # part-6 low-SNR extension
OUT = {}
ALL = ["LoRa", "ICS", "SSK", "PS-ICS", "SSK-ICS", "SSK-PS-ICS", "OPT-4", "OPT-8", "EICS", "LC-32", "PGL-32", "SSK-PGL-16"]

# ---------------------------------------------------------------- Table VI: Eb/N0 per information bit, coded
def P_engine(SF, nm):
    g, p = np.load(f"work/sertab_SF{SF}_{nm}.npy")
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
        p = np.clip(P(esn0), 0, 1)[0]; q = 1 - p
        return -math.expm1(nb * math.log(max(q**7 + 7 * p * q**6, 1e-300)))
    w = S.sr_weights(ch, True)
    p = np.clip(P(esn0 + 10 * np.log10(S._X)), 0, 1); q = 1 - p
    blk = np.log(np.maximum(q**7 + 7 * p * q**6, 1e-300))
    return float(np.sum(w * -np.expm1(nb * blk)))

def eb_info(P, SF, K, D, target, ch, frac=False):
    beta = SF + math.log2(K); bits = 8 * D + 16
    nb = bits / (4 * beta) if frac else math.ceil(bits / (4 * beta))
    h = lambda x: math.log(max(per_coded_static(P, x, nb, ch), 1e-300)) - math.log(target)
    es = optimize.brentq(h, -15, 35, xtol=1e-4)
    return es + 10 * math.log10(7 * nb / bits)

t0 = time.time()
for SF, src in ((7, "engine"), (10, "mc"), (10, "engine")):
    for nm in ALL:
        try:
            P = P_engine(SF, nm) if src == "engine" else P_mc(SF, nm)
        except FileNotFoundError:
            continue
        K = S.KSIZE[nm]; r = {}
        for ch, tg in (("AWGN", 1e-3), ("AS", 0.1)):
            r[f"{ch}_pad20"] = eb_info(P, SF, K, 20, tg, ch)
            r[f"{ch}_avg"] = float(np.mean([eb_info(P, SF, K, D, tg, ch) for D in range(10, 61)]))
        OUT[f"T6|SF{SF}|{src}|{nm}"] = r
print("table VI %.0fs" % (time.time() - t0), flush=True)

# ---------------------------------------------------------------- Table VII: coded pass results, SF10
def run(SF, nm, D, thmax=90.0, eta=0.05, coded=False, h=550e3):
    pr = S.per_profile(T[(SF, nm)], SF, nm, D, h=h, thmax=thmax, eta=eta, coded=coded)
    ToA = S.toa(SF, nm, D, coded); r = {"ToA": ToA}
    for sch, fn in (("r99", S.sched_rule99), ("hr", S.sched_hourly)):
        for pol in ("every", "rel"):
            x = fn(pr, ToA, D, pol); r[f"{sch}_{pol}"] = [x["mean"], x["ci95"], x["pkts"]]
    return r

for nm in ALL:
    for (D, th, eta) in ((20, 90, 0.05), (51, 90, 0.05), (51, 45, 1.0)):
        OUT[f"T7|SF10|{nm}|D{D}|th{th}|eta{eta}"] = run(10, nm, D, th, eta, coded=True)
print("table VII %.0fs" % (time.time() - t0), flush=True)

# ---------------------------------------------------------------- decision table
DEC = ["LoRa", "SSK-PS-ICS", "PGL-32"]
for SF in range(7, 13):
    for nm in DEC:
        if (SF, nm) not in T: continue
        for D in (20, 51):
            for eta in (0.05, 1.0):
                for th in (90, 45):
                    for coded in (False, True):
                        OUT[f"DEC|SF{SF}|{nm}|D{D}|eta{eta}|th{th}|{'c' if coded else 'u'}"] = run(SF, nm, D, th, eta, coded)
print("decision %.0fs" % (time.time() - t0), flush=True)
json.dump(OUT, open("work/phase3b.json", "w"), indent=1)
print("saved", len(OUT))
