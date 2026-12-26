import numpy as np
from fractions import Fraction as Q
a=np.load('s_2129b.npy');b=np.load('s_main3.npy');o=np.load('s_2129.npy')
r=np.random.default_rng(1); pos=0
for i in range(400):
    n=r.integers(2,6); J=r.normal(size=(n+3,n))*10.**r.uniform(-9,3,n) if i%2 else r.normal(size=(n+3,n)); F=J.T@J; k=r.integers(1,n); p=r.permutation(n)
    for q,c in enumerate('D A E mE D A E mE'.split()):
        x,y=a[pos],b[pos]; 
        if np.isfinite(x)!=np.isfinite(y) or (np.isfinite(x) and np.isfinite(y) and abs(x-y)>1e-7*abs(y)):
            cols=[[Q(float(v)) for v in J[:,j]] for j in range(n)]; dot=lambda u,v:sum(s*t for s,t in zip(u,v)); B=[]
            def pr(v):
                for u in B: f=dot(v,u)/dot(u,u); v=[s-f*t for s,t in zip(v,u)]
                return v
            for j in p[k:]: B.append(pr(cols[j]))
            fr=[float(dot(pr(cols[j]),pr(cols[j]))/dot(cols[j],cols[j])) for j in p[:k]]
            R=[pr(cols[j]) for j in p[:k]]; M=[[dot(u,v) for v in R] for u in R]
            print(i,c,'subset' if q<4 else 'all','k',k,'new',x,'first push',o[pos],'main',y,'retained',fr,'diag',[float(M[j][j]) for j in range(k)])
        pos+=1
