import numpy as np, time
M=np.load('work/mu_B8.npy'); n=len(M)
adj=(M<=3); np.fill_diagonal(adj,False)
rng=np.random.default_rng(7)
A=np.load('work/classes_B8.npy')
# start from best greedy
cl=list(np.load('work/best_mu3.npy')); best=len(cl)
inset=np.zeros(n,bool); inset[cl]=True
conf=(~adj[:, inset]).sum(1)   # number of set members each vertex conflicts with (incl. self col false)
t0=time.time(); tabu=np.zeros(n,int); it=0
while time.time()-t0<420:
    it+=1
    out=~inset
    free=np.flatnonzero(out & (conf==0) & (tabu<=it))
    if len(free):
        v=rng.choice(free); inset[v]=True; conf+= ~adj[:,v]; conf[v]-=0
    else:
        one=np.flatnonzero(out & (conf==1) & (tabu<=it))
        if not len(one): 
            # random drop
            u=rng.choice(np.flatnonzero(inset)); inset[u]=False; conf-= ~adj[:,u]; tabu[u]=it+7; continue
        v=rng.choice(one); u=np.flatnonzero(inset & ~adj[v])[0]
        inset[u]=False; conf-= ~adj[:,u]; tabu[u]=it+7
        inset[v]=True; conf+= ~adj[:,v]
    k=inset.sum()
    if k>best:
        S=np.flatnonzero(inset); assert adj[np.ix_(S,S)].sum()==k*(k-1)
        best=k; np.save('work/best_mu3.npy',S); print('mu<=3 set size',best,'iter',it,flush=True)
print('final',best)
