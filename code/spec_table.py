import json, sys, numpy as np
sys.path.insert(0, '.')
from schemes import SCHEMES
from spectrum import stream, psd, aclr, obw99
names = ["LoRa","ICS","SSK","PS-ICS","SSK-ICS","SSK-PS-ICS","OPT-4","OPT-8","EICS","LC-32","PGL-32","SSK-PGL-16"]
out = {}
for SF in (7, 9, 10, 12):
    N = 2**SF; nsym = int(max(60, 6e6 / (N * 16)))
    for nm in names:
        p, d = SCHEMES[nm]
        x = stream(SF, p, d, nsym=nsym, OS=16, phase="continuous", seed=SF)
        f, P = psd(x, SF)
        out[f"SF{SF}|{nm}"] = {"aclr_db": round(float(aclr(f, P)), 2), "obw99_khz": round(float(obw99(f, P)) / 1e3, 2), "B": len(p[0])}
        print(SF, nm, out[f"SF{SF}|{nm}"], flush=True)
    json.dump(out, open('work/spec_table.json', 'w'), indent=1)
