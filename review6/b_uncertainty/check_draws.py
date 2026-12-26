"""posterior_draws / predictive_band / save-load: moments, quantiles, noise mixing, against theory and the exact linear band."""
from common import *
m=load(LINEAR); r=reactor(m); t=np.linspace(.5,4,6); rng=np.random.default_rng(0); C0=np.zeros(2)
Y=np.stack([3*t,1*t],1)+np.array([.3,.05])*rng.standard_normal((6,2))
for tr in ("none","positive_log"):
  for sig in (np.array([.3,.05]),"estimate"):
    f,w=quiet(aquakin.calibrate,r,C0,Y,t,["a","b"],loss="nll",sigma=sig,transforms={"a":tr,"b":tr},optimizer=OPT,laplace=aquakin.LaplaceConfig(method="gauss_newton"))
    d=f.posterior_draws(m,60000,seed=1); p=tempfile.mkdtemp()+"/s"; f.save(p); g=aquakin.load_calibration(p)
    print(tr,sig if isinstance(sig,str) else "known","load draws equal",np.array_equal(d,g.posterior_draws(m,60000,seed=1)),"intervals equal",f.intervals()==g.intervals())
    for i,n in enumerate(("a","b")):
        x=d[:,m.param_index[n]]; print("  ",n,"draws 95%",np.quantile(x,[.025,.975]).round(4),"intervals",np.round(f.intervals()[n],4))
    b=f.predictive_band(r,C0,np.array([1.,10.]),n_draw=2000,seed=1); dd=f.posterior_draws(m,2000,seed=1)
    s=dd[:,[m.param_index["a"],m.param_index["b"]]].sum(1)
    print("   band Y1(10) got",b.lo[1,0],b.hi[1,0],"right",*np.quantile(s*10,[.025,.975]),"| Y1(1)",b.lo[0,0],np.quantile(s,.025))
    if sig is not None and tr=="none":
        # exact posterior of a+b from grid (2-D, sigma integrated out)
        A,B=np.meshgrid(np.linspace(1,3,801),np.linspace(.8,1.2,801),indexing="ij")
        e1=((A[...,None]+B[...,None])*t-Y[:,0]);e2=(B[...,None]*t-Y[:,1]); s1=(e1**2).sum(-1);s2=(e2**2).sum(-1)
        L=-s1/2/.09-s2/2/.0025 if not isinstance(sig,str) else -3*np.log(s1)-3*np.log(s2); W=np.exp(L-L.max());W/=W.sum()
        for nm,G in(("a",A),("b",B)):
            c=W.sum(1 if nm=="a" else 0); g1=np.linspace(1,3,801) if nm=="a" else np.linspace(.8,1.2,801); print("   exact",nm,np.interp([.025,.975],np.cumsum(c),g1))
