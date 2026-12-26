"""PGL-based codebooks from the 42 PGL(2,7) translation classes (labeling of pgl.py: Singer cycle
sigma(z) = (z+2)/(5z+1), orbit inf,3,6,5,0,2,1,4 -> 0..7).
  PGL-32     : the 32 classes with the smallest SF7 adjacent-channel leakage (min over translates, from
               rank_spec.py -> leak_SF7.npy), each represented by its translate of smallest leakage; the
               identity (LoRa pattern) is kept untranslated.
  SSK-PGL-16 : the 16 classes listed in sskpgl16_idx.npy (selected by a search for small cross-direction
               coupling, X42_SF7.npy from run_cross.py), translates chosen in the same way.
Writes work/PGL32.npy and work/SSKPGL16.npy (row order may differ from the delivered files; the sets are equal)."""
import os, numpy as np
WORK = os.environ.get("ICSS_WORK", "work")
A = np.load(os.path.join(WORK, "pgl_B8.npy")); r = np.load(os.path.join(WORK, "leak_SF7.npy"))
a = 10 * np.log10(r[:, :, 0] / r[:, :, 1])
def rep(c): return (A[c] + (0 if c == 0 else int(a[c].argmin()))) % 8
top = sorted(np.argsort(a.min(1))[:32].tolist())
P32 = np.array([rep(c) for c in top])
idx = sorted(np.load(os.path.join(WORK, "sskpgl16_idx.npy")).tolist())
S16 = np.array([rep(c) for c in idx])
if __name__ == "__main__":
    for nm, X in (("PGL32", P32), ("SSKPGL16", S16)):
        f = os.path.join(WORK, nm + ".npy")
        if os.path.exists(f):
            old = set(map(tuple, np.load(f))); print(nm, "identical set to existing file:", old == set(map(tuple, X)))
        else:
            np.save(f, X); print("wrote", f)
