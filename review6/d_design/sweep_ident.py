from common import *
import warnings
from aquakin.plant import *
def chk(nm,g,r,tol=1e-4):
    g=np.asarray(g,float);r=np.asarray(r,float); s=np.nanmax(np.abs(r)); e=np.abs(g-r).max()/s; print(f"{nm:80s} {e:.1e}", "BAD" if not e<=tol else "",flush=True)
m=load(CHAIN); order=[m.param_index[n] for n in NAMES]; R=tight(m); C0=np.array([1.,.2,.1]); p0=np.array([.3,.12,.2]); pj=np.zeros(3); pj[order]=p0
rng=np.random.default_rng(2)
# (d) identifiability full vs truth at ill conditioning (mpmath)
from fractions import Fraction as Fr
def exact_std(A):
    n=A.shape[1]; Q=[[Fr(float(x)) for x in r] for r in A]
    M=[[sum(r[i]*r[j] for r in Q) for j in range(n)]+[Fr(int(i==k)) for k in range(n)] for i in range(n)]
    for i in range(n):
        q=M[i][i]; M[i]=[x/q for x in M[i]]
        for k in range(n):
            if k!=i: f=M[k][i]; M[k]=[a-f*b for a,b in zip(M[k],M[i])]
    return np.sqrt([float(M[i][n+i]) for i in range(n)])
for eps in(1e-3,1e-5,1e-6,1e-7,1e-10):
    A=rng.normal(size=(12,3)); A[:,2]=A[:,1]*2+eps*A[:,2]; A=A*[1,1e-4,1e5]
    ref=exact_std(A)
    F=aquakin.FisherInformation(matrix=A.T@A,names=list("abc"),transforms=["none"]*3,values=dict(a=1.,b=1.,c=1.),jacobian=A)
    fu=aquakin.identifiability(F,bound="full"); co=aquakin.identifiability(F)
    print("eps",eps,"full/true",np.array(list(fu.std.values()))/ref,"cond/true",np.array(list(co.std.values()))/ref,"load",{k:round(v,3) for k,v in co.directions[0].loadings.items()},"corr bc",fu.correlation[1,2], co.correlation[1,2],"gamma",co.collinearity_index(["b","c"]))
