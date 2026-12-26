import sys, json, numpy as np
sys.path.insert(0,'.')
from engine_awgn import Scheme, union_ser, ebn0_for_fn
from schemes import SCHEMES
nm=sys.argv[1]; tg=[1e-2,1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9]
p,d=SCHEMES[nm]; Sc=Scheme(7,p,d)
out={"eng":[Sc.ebn0_for(t,-2,20) for t in tg]}
if nm in ("EICS","PGL-32","LoRa"): out["uni"]=[ebn0_for_fn(union_ser,Sc,t) for t in tg]
json.dump(out,open(f'work/f5a_{nm}.json','w')); print(nm,out)
