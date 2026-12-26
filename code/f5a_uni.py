import sys, json
sys.path.insert(0,'.')
from engine_awgn import Scheme, union_ser, ebn0_for_fn
from schemes import SCHEMES
nm=sys.argv[1]; tg=[1e-2,1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9]
p,d=SCHEMES[nm]; Sc=Scheme(7,p,d)
out={"uni":[ebn0_for_fn(union_ser,Sc,t) for t in tg]}
json.dump(out,open(f'work/f5a_uni_{nm}.json','w')); print(nm,out)
