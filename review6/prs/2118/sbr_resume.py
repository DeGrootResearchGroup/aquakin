from sbr_mk import *
import pickle
print(aquakin.__file__)
new=pickle.load(open("2118/sbr_new.pkl","rb")); old=pickle.load(open("2118/sbr_old.pkl","rb"))
p=plant()
def go(y0,t0):
    t=np.linspace(t0,7*PER+PER*1.0,1201); sol=p.solve((t0,t[-1]),y0=y0,t_eval=jnp.asarray(t),rtol=1e-7,atol=1e-7)
    e,q=solids(sol,"effluent"); w,qw=solids(sol,"waste"); return np.trapezoid(e*q,t),np.trapezoid(w*qw,t)
for (t0,sn),(_,so) in zip(new,old):
    tau=t0-6*PER; ph=PH[min(np.searchsorted(CUM,tau,side="right")-1,7)][0]
    truth=go(p.state_from_named(sn),t0)
    cut={"sbr0":{k:v for k,v in sn["sbr0"].items() if k!="supernatant.ratio"}}
    r=sn["sbr0"].get("supernatant.ratio"); 
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always"); y=p.state_from_named(cut); yo=p.state_from_named(so)
    g=go(y,t0); o=go(yo,t0)
    print(f"{ph:8s} c={sn['sbr0']['clarity']:.4f} r={r:.4f} 1-c={1-sn['sbr0']['clarity']:.4f}: effluent solids g truth {truth[0]:9.1f} ratio-dropped {g[0]:9.1f} ({100*(g[0]/truth[0]-1):+.1f}%) | waste {truth[1]:.1f} {g[1]:.1f} | from 0.6.0 state (c={so['sbr0']['clarity']:.4f}) {o[0]:9.1f} warns {len(W)}")
