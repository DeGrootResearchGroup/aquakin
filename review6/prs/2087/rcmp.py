import json,collections
a,b=(json.load(open(f"rnd_{t}.json")) for t in("cs2","ck")); n=0
print("errors",collections.Counter(x[1][:60] for x in a if len(x)==2).most_common(4))
import numpy as np
for x,y in zip(a,b):
    if len(x)!=len(y): print(x[:2],y[:2]); continue
    if len(x)==5:
        P,Q=np.array(x[2]).ravel(),np.array(y[2]).ravel(); s=np.array(x[1]),np.array(y[1])
        same=x[3]==y[3] and P.shape==Q.shape and np.array_equal(P,Q,equal_nan=True) and s[0].shape==s[1].shape and np.array_equal(*s,equal_nan=True)
        if not same: n+=1; n<9 and print("DIFF",x[0],x[1:4],y[1:4])
print("differ",n,"of",len(a),"unlocated",sum(len(x)==5 and x[3]>0 for x in a),sum(len(x)==5 and x[3]>0 for x in b))
