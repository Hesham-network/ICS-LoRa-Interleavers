"""Capture thresholds with the standard frame (Section V-D): re-evaluates the SER-vs-SIR curves of
collide.py (work/collide.json) for a 20-byte payload of L = ceil((8D+16-4SF+28)/beta) uncoded symbols
and survival probability 0.9  ->  work/collide_hdr.json"""
import json, math, numpy as np
d = json.load(open("work/collide.json")); bits = {"LoRa": 0, "SSK-PS-ICS": 2, "PGL-32": 5}; out = {}
for k, v in d.items():
    SF = int(k[2:k.index("|")]); A = k.split("|")[1].split("<-")[0]
    beta = SF + bits[A]; L = math.ceil((8 * 20 + 16 - (4 * SF - 28)) / beta)
    sirs = np.array(v["sir"]); ser = np.array(v["ser"]); n = 20000 if SF == 7 else 6000
    target = 1 - 0.9**(1 / L); lo = np.log(np.maximum(ser, 0.5 / n)); thr = None
    for j in range(len(sirs) - 1):
        if ser[j] >= target > ser[j + 1]:
            thr = sirs[j] + (np.log(target) - lo[j]) / (lo[j + 1] - lo[j]); break
    out[k] = {"L": L, "threshold_db": None if thr is None else round(float(thr), 2)}; print(k, out[k])
json.dump(out, open("work/collide_hdr.json", "w"), indent=1)
