import numpy as np
from pgl import cd_matrix
A=np.load('work/classes_B8.npy'); M=np.load('work/mu_B8.npy'); n=len(A)
# A2[i,j] = number of d with c_d = 2 ; feasible iff mu<=2
idx0=0  # identity class index
assert (A[0]==np.arange(8)).all()
rng=np.random.default_rng(0)
def A2row(i, S):
    C=cd_matrix(A[[i]],A[S])[0]; return (C==2).sum(1)
best={}
for K in (4,8):
    bestc=None
    for rest in range(400):
        S=[0]
        while len(S)<K:
            cand=np.flatnonzero(np.all(M[S]<=2,axis=0)); cand=np.setdiff1d(cand,S)
            if not len(cand): break
            samp=rng.choice(cand,min(300,len(cand)),replace=False)
            sc=np.array([A2row(c,S).sum() for c in samp]); v=samp[np.argmin(sc+rng.random(len(samp))*0.5)]
            S.append(int(v))
        if len(S)<K: continue
        C=cd_matrix(A[S],A[S]); tot=sum((C[a,b]==2).sum() for a in range(K) for b in range(a+1,K))
        if bestc is None or tot<bestc[0]: bestc=(tot,S)
    best[K]=bestc; print('K',K,'min #(pair,d) with c=2:',bestc[0],'pairs',K*(K-1)//2,' '.join(''.join(map(str,A[s])) for s in bestc[1]),flush=True)
    np.save(f'work/OPT{K}.npy',A[bestc[1]])
