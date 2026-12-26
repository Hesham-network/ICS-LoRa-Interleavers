import sys, json, time, numpy as np
from engine_awgn import Scheme, union_ser
from schemes import SCHEMES
SF=int(sys.argv[1]); names=sys.argv[2].split(',')
gsdb=np.arange(-6,26.01,0.5)
for nm in names:
    t0=time.time(); S=Scheme(SF,*SCHEMES[nm])
    ser=[]; 
    for gd in gsdb:
        eb=gd-10*np.log10(S.beta); ser.append(S.ser(eb))
    np.save(f'work/sertab_SF{SF}_{nm}.npy',np.vstack([gsdb,ser]))
    print(SF,nm,f'{time.time()-t0:.0f}s',flush=True)
