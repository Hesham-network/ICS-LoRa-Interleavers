"""Pass-level runner: pass-level results from the GPU SER tables (part 4).
Usage: python3 phase3.py <icss_r1_results_part4.json>   ->  work/phase3.json
"""
import json, sys, itertools, time
import numpy as np
import system as S

T = S.load_tables(sys.argv[1] if len(sys.argv) > 1 else "work/gpu_results_part4.json",
                  sys.argv[2] if len(sys.argv) > 2 else None)          # part-6 low-SNR extension
OUT = {}
def have(SF, nm): return (SF, nm) in T

def run(SF, nm, D, h=550e3, thmax=90.0, eta=0.05, fnorm=True):
    pr = S.per_profile(T[(SF, nm)], SF, nm, D, h=h, thmax=thmax, eta=eta, fstate_norm=fnorm)
    ToA = S.toa(SF, nm, D)
    r = {"ToA": ToA}
    for sch, fn in (("r99", S.sched_rule99), ("hr", S.sched_hourly)):
        for pol in ("every", "rel"):
            x = fn(pr, ToA, D, pol); r[f"{sch}_{pol}"] = [x["mean"], x["ci95"], x["pkts"]]
    r["per_min"] = float(pr["per"].min())
    return r

ALL10 = [s for s in ["LoRa", "ICS", "SSK", "PS-ICS", "SSK-ICS", "SSK-PS-ICS", "OPT-4", "OPT-8", "EICS", "LC-32", "PGL-32", "SSK-PGL-16"] if have(10, s)]
t0 = time.time()
# 1) Table V (new): SF10 and SF12 scenarios, both schedules
for nm in ALL10:
    for (D, th, eta) in ((20, 90, 0.05), (51, 90, 0.05), (51, 45, 1.0), (51, 45, 0.05)):
        OUT[f"TV|SF10|{nm}|D{D}|th{th}|eta{eta}"] = run(10, nm, D, thmax=th, eta=eta)
for nm in [s for s in ["LoRa", "ICS", "SSK", "PS-ICS", "SSK-ICS", "SSK-PS-ICS", "PGL-32", "SSK-PGL-16"] if have(12, s)]:
    for D in (20, 51):
        OUT[f"TV|SF12|{nm}|D{D}|th90|eta0.05"] = run(12, nm, D)
print("table V done %.0fs" % (time.time() - t0), flush=True)
# 2) best SF per scheme
for nm in ["LoRa", "PS-ICS", "SSK-PS-ICS", "PGL-32"]:
    for SF in range(7, 13):
        if not have(SF, nm): continue
        for D in (20, 51):
            for th in (90, 45):
                OUT[f"BSF|SF{SF}|{nm}|D{D}|th{th}"] = run(SF, nm, D, thmax=th)
print("best SF done %.0fs" % (time.time() - t0), flush=True)
# 3) sensitivity at SF10 (one factor at a time around 550 km, 90 deg, 20 B, eta 0.05)
SENS = ["LoRa", "SSK-PS-ICS", "EICS", "LC-32", "PGL-32", "SSK-PGL-16"]
for nm in [s for s in SENS if have(10, s)]:
    for h in (400e3, 550e3, 800e3, 1200e3):
        OUT[f"SENS|alt|{nm}|{int(h/1e3)}"] = run(10, nm, 20, h=h)
    for th in (20, 30, 45, 60, 90):
        OUT[f"SENS|elev|{nm}|{th}"] = run(10, nm, 20, thmax=th)
    for D in (10, 20, 51, 100):
        OUT[f"SENS|D|{nm}|{D}"] = run(10, nm, D)
    for eta in (0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0):
        OUT[f"SENS|eta|{nm}|{eta}"] = run(10, nm, 20, eta=eta)
        OUT[f"SENS|eta51|{nm}|{eta}"] = run(10, nm, 51, eta=eta)
    OUT[f"SENS|fhsraw|{nm}"] = run(10, nm, 20, fnorm=False)
    OUT[f"SENS|fhsraw51|{nm}"] = run(10, nm, 51, fnorm=False)
print("sensitivity done %.0fs" % (time.time() - t0), flush=True)
json.dump(OUT, open("work/phase3.json", "w"), indent=1)
print("saved", len(OUT))
