"""Task 22a: B=16 at SF7 (Theorem 1 condition), B x SF spectrum table, spectrum-vs-rho, LoRa SF5-12 equal-SE curve."""
import json, math, numpy as np, sys
sys.path.insert(0, '.')
from coupling import rho_pair, set_rho
from spectrum import stream, psd, aclr, obw99
from pgl import pgl_set, cd_matrix
from engine_awgn import Scheme
OUT = {}
# (A) B = 16 at SF7 vs SF8: perfect shuffle and a random permutation against the identity
PS16 = [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15]
rng = np.random.default_rng(7); R16 = list(rng.permutation(16))
for name, p in (("PS16", PS16), ("rand16", R16)):
    c = np.bincount((np.array(p) - np.arange(16)) % 16, minlength=16)
    for SF in (7, 8, 9, 10):
        N = 2**SF
        OUT[f"B16|{name}|SF{SF}"] = {"aligned_formula_cmax_over_B": float(c.max() / 16), "true_allbin": float(rho_pair(N, list(range(16)), p)),
                                      "B2_divides_N": N % 256 == 0}
print("A done", flush=True)
# (B) low-mu sets for B = 4, 8, 16
def greedy(B, K, mu, seed=0, tries=200000):
    rng = np.random.default_rng(seed); S = [np.arange(B)]
    for _ in range(tries):
        if len(S) >= K: break
        p = rng.permutation(B)
        if all(np.bincount((p - q) % B, minlength=B).max() <= mu and np.bincount((q - p) % B, minlength=B).max() <= mu for q in S):
            S.append(p)
    return [list(map(int, s)) for s in S]
_, C4 = pgl_set(3)                       # B = 4: 6 classes, mu = 2
_, C8 = pgl_set(7)
P32 = [list(map(int, r)) for r in np.load('work/PGL32.npy')]
S16 = greedy(16, 32, 2, seed=1)
SETS = {"B4-PGL6": [list(c) for c in C4], "B8-PGL8": P32[:8], "B8-PGL32": P32, "B16-mu2": S16[:8], "B16-mu2-32": S16,
        "B4-ICS2": [[0, 1, 2, 3], [0, 2, 1, 3]], "B8-PS2": [list(range(8)), [0, 2, 4, 6, 1, 3, 5, 7]], "B16-PS2": [list(range(16)), PS16]}
OUT["S16_size"] = len(S16)
print("B16 greedy K =", len(S16), flush=True)
for nm, S in SETS.items():
    B = len(S[0])
    for SF in (7, 8, 9, 10, 12):
        N = 2**SF
        if N % B: continue
        nsym = int(max(40, 4e6 / (N * 16)))
        x = stream(SF, S, None, nsym=nsym, OS=16, phase="continuous", seed=SF)
        f, P = psd(x, SF)
        r = {"B": B, "K": len(S), "aclr_db": float(aclr(f, P)), "obw99_khz": float(obw99(f, P) / 1e3)}
        if SF in (7, 10) and len(S) <= 8:
            r["rho_allbin"] = float(set_rho(N, S))
        OUT[f"SPEC|{nm}|SF{SF}"] = r
        print(nm, SF, r, flush=True)
json.dump(OUT, open('work/t22a.json', 'w'), indent=1)
# (C) LoRa SF5..SF12 Eb/N0 at SER 1e-3 / 1e-5 (equal-spectral-efficiency curve)
for SF in range(5, 13):
    S = Scheme(SF, [np.arange(8)], [1])
    OUT[f"LORA|SF{SF}"] = {"bpsHz": SF / 2**SF, "eb_1e3": S.ebn0_for(1e-3), "eb_1e5": S.ebn0_for(1e-5)}
    print("LoRa", SF, OUT[f"LORA|SF{SF}"], flush=True)
json.dump(OUT, open('work/t22a.json', 'w'), indent=1)
print("done")
