from common import *
from scipy.integrate import solve_ivp
M=aquakin.load_model_from_file(os.path.join(os.path.dirname(os.path.abspath(__file__)),"nl.yaml"))
P0=np.asarray(M.default_parameters())
def rhs(t,y,p,f):
    a,b,c=np.maximum(y,0); r1=p[0]*a*(f(t) if callable(f) else f); r2=p[1]*b*b; r3=p[2]*c/(p[3]+c)
    return np.array([-r1+1.5*r3,r1-2*r2,r2-r3])
def ref(y0,t0,te,p,f=1.,brk=()):
    """piecewise at brk; te ascending"""
    te=np.asarray(te,float); out=np.empty((len(te),3)); y=np.asarray(y0,float); t=t0
    for b in sorted([x for x in brk if x>t0 and x<te[-1]])+[te[-1]]:
        s=solve_ivp(rhs,(t,b),y,args=(p,f),method="LSODA",rtol=1e-12,atol=1e-14,dense_output=False,t_eval=np.unique(np.r_[te[(te>t)&(te<=b)],b]))
        i=(te>t)&(te<=b); out[i]=s.y.T[np.searchsorted(s.t,te[i])]; y=s.y[:,-1]; t=b
    out[te==t0]=y0
    return out
