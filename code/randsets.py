import numpy as np, json, time, sys
from engine_awgn import Scheme, union_ser, ebn0_for_fn
from pgl import cd_matrix
SF=7; out=[]
for seed in range(int(sys.argv[2]), int(sys.argv[2])+int(sys.argv[1])):
    rng=np.random.default_rng(seed); S=[np.arange(8)]
    while len(S)<32:
        p=rng.permutation(8)
        C=cd_matrix(np.array([p]),np.array(S))[0]
        if C.max()==8: continue          # identifiable: redraw translates/repeats
        S.append(p)
    mu=cd_matrix(np.array(S),np.array(S)); np.einsum('iid->id',mu)[:]=0; mu=int(mu.max())
    sc=Scheme(SF,S,[1]*32)
    e5=ebn0_for_fn(union_ser,sc,1e-5); e3=ebn0_for_fn(union_ser,sc,1e-3)
    out.append(dict(seed=seed,mu=mu,u5=round(e5,3),u3=round(e3,3))); print(out[-1],flush=True)
    json.dump(out,open(f'work/randsets_SF7_{sys.argv[2]}.json','w'))
