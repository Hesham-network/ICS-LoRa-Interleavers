import numpy as np, itertools, sys
reps=np.load('work/pgl_B8.npy')
def wave(N,m,p,u=1):
    n=np.arange(N); s=np.exp(1j*np.pi*u*n**2/N+2j*np.pi*m*n/N)
    B=len(p); Q=N//B; return s.reshape(B,Q)[p].reshape(-1)
def deint(N,y,p):
    B=len(p); Q=N//B; out=np.empty_like(y).reshape(B,Q); out[p]=y.reshape(B,Q); return out.reshape(-1)
def corrs(N,pi,pj,ui=1,uj=1):
    """max over m mod B and all k of |<x_{k,j},x_{m,i}>|/N"""
    B=len(pi); best=0; n=np.arange(N)
    for m in range(B):
        x=wave(N,m,pi,ui); y=deint(N,x,pj)
        z=np.abs(np.fft.fft(y*np.exp(-1j*np.pi*uj*n**2/N)))/N
        best=max(best,z.max())
    return best
SF=int(sys.argv[1]); N=2**SF; K=len(reps)
M=np.zeros((K,K))
for a,b in itertools.combinations(range(K),2):
    M[a,b]=M[b,a]=corrs(N,reps[a],reps[b])
np.save(f'work/M42_SF{SF}.npy',M)
print('SF',SF,'all-bin rho_max over 42:',round(M.max(),4))
# check aligned = 0.25 sanity: identity vs perfect shuffle
ps=np.array([0,2,4,6,1,3,5,7]); print(' PS vs id all-bin',round(corrs(N,np.arange(8),ps),4))
