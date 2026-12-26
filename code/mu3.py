import numpy as np, itertools, time
B=8
allc=sorted({min(tuple((x+d)%B for x in p) for d in range(B)) for p in itertools.permutations(range(B))})
A=np.array(allc,dtype=np.int8); n=len(A)
M=np.zeros((n,n),np.int8)
for i in range(n):
    D=(A[i][None,:]-A)%B
    M[i]=np.max(np.stack([(D==d).sum(1) for d in range(B)]),0)
np.fill_diagonal(M,0)
np.save('work/mu_B8.npy',M); np.save('work/classes_B8.npy',A)
print('classes',n,'mu histogram',np.bincount(M[np.triu_indices(n,1)]),flush=True)
for mu in (3,4):
    adj=(M<=mu); np.fill_diagonal(adj,False)
    rng=np.random.default_rng(1); best=[]
    t0=time.time()
    while time.time()-t0<240:
        cand=np.ones(n,bool); cl=[]
        while cand.any():
            idx=np.flatnonzero(cand)
            # pick vertex with most candidate neighbours among a random sample
            samp=rng.choice(idx,min(len(idx),60),replace=False)
            deg=adj[np.ix_(samp,idx)].sum(1); v=samp[np.argmax(deg+rng.random(len(samp)))]
            cl.append(v); cand&=adj[v]; cand[v]=False
        if len(cl)>len(best): best=cl; print(' mu<=%d: clique %d'%(mu,len(best)),flush=True)
    np.save(f'work/best_mu{mu}.npy',np.array(best))
