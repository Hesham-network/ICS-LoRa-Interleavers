import numpy as np, sys
from coupling import *
S=np.load('work/pgl_B8.npy'); K=len(S)
SF=int(sys.argv[1]); N=2**SF
same=max(rho_pair(N,S[a],S[b]) for a in range(K) for b in range(a+1,K))
C=np.array([[rho_pair(N,S[a],S[b],1,-1) for b in range(K)] for a in range(K)])
np.save(f'work/X42_SF{SF}.npy',C)
print(f'SF{SF}: same-dir all-bin max {same:.4f}; cross-dir max {C.max():.4f}, diag {np.diag(C).max():.4f}',flush=True)
