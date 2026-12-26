import numpy as np, json
from spectrum import *
A=np.load('work/pgl_B8.npy'); res=np.zeros((42,8,2))
for SF in (7,):
    for c in range(42):
        for d in range(8):
            p=(A[c]+d)%8
            x=stream(SF,[p],nsym=120,phase="continuous",seed=c*8+d); f,P=psd(x,SF)
            inb=np.abs(f)<=62.5e3; adj=(np.abs(np.abs(f)-200e3)<=62.5e3)
            res[c,d]=[P[adj].sum()/2/P.sum(), P[inb].sum()/P.sum()]
        print(c, np.round(10*np.log10(res[c,:,0]/res[c,:,1]),1).tolist(), flush=True)
np.save('work/leak_SF7.npy',res)
