import numpy as np, itertools, json
from coupling import *
P=lambda s:[np.array([int(c) for c in w]) for w in s.split()]
LC8=P("01234567 32176054 26053174 03472615 61574320 46135027 07125634 53764021")
LC32=P("01234567 50142637 13054672 31674502 37204651 50631742 62310475 04625731 06472351 51760423 15472603 34712506 25413076 45107236 41730265 60275413 60451723 27650341 75624310 23615740 62135047 30512467 63741520 06327514 70615234 61304752 51327640 21043765 54607132 03617452 16025473 70534216")
PGL=list(np.load('work/pgl_B8.npy'))
res={}
for nm,S in (("LC-8",LC8),("LC-32",LC32),("PGL-42",PGL)):
    for SF in (7,10):
        N=2**SF; act=0; bnd=0; ratio=[]
        for a,b in itertools.combinations(range(len(S)),2):
            r=rho_pair(N,S[a],S[b]); bd=dirichlet_bound(N,S[a],S[b])
            assert bd>=r-1e-9,(nm,SF,a,b,r,bd)
            act=max(act,r); bnd=max(bnd,bd)
        res[f"{nm}|SF{SF}"]=(round(act,4),round(bnd,4)); print(nm,SF,'actual',round(act,4),'bound',round(bnd,4),flush=True)
json.dump(res,open('work/bound_check.json','w'))
