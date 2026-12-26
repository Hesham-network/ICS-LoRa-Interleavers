"""All-bin, all-residue correlation of every pair of the 42 PGL(2,7) classes (labeling of pgl.py), SF7-SF12."""
import numpy as np, itertools, sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); WORK = os.path.join(HERE, '..', 'work')
exec(open(os.path.join(HERE, 'allbin.py')).read().split("SF=int")[0].replace("reps=np.load('work/pgl_B8.npy')", ""))
A = np.load(os.path.join(WORK, 'pgl_B8.npy')); out = {}
for SF in range(7, 13):
    N = 2**SF; mx = max(corrs(N, A[a], A[b]) for a, b in itertools.combinations(range(42), 2))
    out[SF] = mx; print(SF, round(mx, 4), flush=True)
