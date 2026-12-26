"""Packet-level validation tables (Section S-VII): model PER (11)/(12) with the Monte Carlo SER tables
versus the packet-level Monte Carlo results of GPU part 6 (standard frame, 'VH|' entries) -> work/pktval_hdr.json,
and of GPU part 4 (frame without header, 'V|' entries, model system_v1_noheader) -> work/pktval.json"""
import json, math, system as S, system_v1_noheader as S0
def wilson(p, n, z=1.96):
    den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0, c - h), min(1, c + h)
T = S.load_tables("work/gpu_results_part4.json", "work/gpu_results_part6.json")
T0 = S.load_tables("work/gpu_results_part4.json")
d6 = json.load(open("work/gpu_results_part6.json")); rows = []
for k, v in d6.items():
    if not k.startswith("VH|"): continue
    pm = S.per(T[(v["SF"], v["scheme"])], v["SF"], v["scheme"], v["D"], v["snr_db"], v["state"], v["fres"], coded=v["coded"])
    po = S.per(T0[(v["SF"], v["scheme"])], v["SF"], v["scheme"], v["D"], v["snr_db"], v["state"], v["fres"], coded=v["coded"])
    lo, hi = wilson(v["per"], v["npkt"])
    rows.append([v["scheme"], v["SF"], v["D"], v["state"], v["snr_db"], round(v["fres"] / -279, 2), v["coded"], v["per"], lo, hi, pm, po])
json.dump(rows, open("work/pktval_hdr.json", "w")); print("standard frame: max |model-MC| =", max(abs(r[10] - r[7]) for r in rows))
T4 = S0.load_tables("work/gpu_results_part4.json"); d4 = json.load(open("work/gpu_results_part4.json")); rows = []
for k, v in d4.items():
    if not k.startswith("V|"): continue
    pm = S0.per(T4[(v["SF"], v["scheme"])], v["SF"], v["scheme"], v["D"], v["snr_db"], v["state"], v["fres"])
    lo, hi = wilson(v["per"], v["npkt"])
    rows.append((v["scheme"], v["SF"], v["D"], v["state"], v["snr_db"], round(v["fres"] / -279, 2), v["per"], lo, hi, pm))
json.dump(rows, open("work/pktval.json", "w")); print("headerless frame: max |model-MC| =", max(abs(r[9] - r[6]) for r in rows))
