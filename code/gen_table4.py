"""Table IV analytical columns: engine (8), union bound and single-competitor lower bound at SER 1e-3 and 1e-5,
SF7 and SF10, every scheme  ->  work/table4_new.json  (slow for the 32-pattern sets: about 10-30 min each)."""
import json, os, sys
from engine_awgn import Scheme, union_ser, lower_ser, ebn0_for_fn
from schemes import SCHEMES
WORK = os.environ.get("ICSS_WORK", "work")
names = sys.argv[1:] or list(SCHEMES)
path = os.path.join(WORK, "table4_new.json")
out = json.load(open(path)) if os.path.exists(path) else {}
for nm in names:
    p, d = SCHEMES[nm]
    for SF in (7, 10):
        S = Scheme(SF, p, d); r = {}
        for t in (1e-3, 1e-5):
            r[f"eng{t:g}"] = round(S.ebn0_for(t), 3)
            r[f"uni{t:g}"] = round(ebn0_for_fn(union_ser, S, t), 3)
            r[f"low{t:g}"] = round(ebn0_for_fn(lower_ser, S, t, lo=-6.0), 3)
        out.setdefault(nm, {})[f"SF{SF}"] = r; print(nm, SF, r, flush=True)
        json.dump(out, open(path, "w"), indent=1)
