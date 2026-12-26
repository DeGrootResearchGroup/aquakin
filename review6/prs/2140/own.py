"""Own standard deviations: residuals and central differences on plain solves at the fitted values; chi2/(N-p). No use of fit_uncertainty."""
import warnings; warnings.simplefilter("ignore")
import sys,json,time,numpy as np, jax, jax.numpy as jnp, aquakin
from tests.validation import test_asm3_biop_rieger_calibration as R, test_asm3_biop_delft_haarlem as D, test_asm3_koch_batch as K, test_wats_sewer_carbon as W, test_asm2d_tud_lab_sbr as T
print(aquakin.__file__); out=sys.argv[1]; own="own" in sys.argv; V={}
def analyse(tag,fit,res,x,names,bound=()):
    """res(x)->weighted residuals (finite ones only); x fitted vector."""
    V[tag]={n:float(v) for n,v in fit.params_named.items()}; V[tag]["_std"]={k:float(v) for k,v in (fit.params_named_std or {}).items()}; V[tag]["_bound"]=list(fit.at_bound)
    json.dump(V,open(out,"w"),indent=1)
    if not own: print(tag,V[tag],flush=True); return
    x=np.asarray(x,float); r=res(x); N=r.size; keep=[i for i,n in enumerate(names) if n not in bound]; J=[]
    for h in (1e-3,):
        for i in keep:
            d=np.zeros_like(x); d[i]=h*x[i]; J.append((res(x+d)-res(x-d))/(2*d[i]))
    J=np.array(J).T; p=len(keep); C=np.linalg.inv(J.T@J); f=np.sqrt(r@r/(N-p)); s=np.sqrt(np.diag(C))
    print(f"## {tag}: N={N} (fit says {fit.n_observations}) p={p} chi2={r@r:.3f} factor={f:.3f} grad/std {np.abs(J.T@r*s).max():.2g}")
    for k,i in enumerate(keep): print(f"   {names[i]:10s} {x[i]:.5g}  sd(noise) {s[k]:.4g}  sd*max(1,f) {s[k]*max(1,f):.4g}   sd*f {s[k]*f:.4g}   package sd {V[tag]['_std'].get(names[i], [v for q,v in V[tag]['_std'].items() if q.split('.')[-1]==names[i]] or float('nan'))}",flush=True)
b=aquakin.load_model("asm3_biop"); a3=aquakin.load_model("asm3"); w=aquakin.load_model("wats_sewer"); tu=aquakin.load_model("asm2d_tud")
def setp(m,names,x,base=None):
    p=m.default_parameters() if base is None else base
    for n,v in zip(names,x): p=p.at[m.param_index[n]].set(v)
    return p
TOL=dict(rtol=1e-9,atol=1e-9)
def solve(m,C0,t,p,cond):
    re=aquakin.BatchReactor(m,cond,settings=aquakin.SolverSettings(rtol=1e-9,atol=1e-9)); return np.asarray(re.solve(C0,(0.,float(t[-1])),jnp.asarray(np.r_[0.,t]) if t[0]>0 else jnp.asarray(t),params=p).C)[1 if t[0]>0 else 0:]
def fv(fit,m,names): return [float(fit.params[m.param_index[n]]) for n in names]
def bn(fit): return {q.split(".")[-1] for q in fit.at_bound}
which=set(a for a in sys.argv[2:] if a!="own")
if not which or "R" in which:
  for free in (("qPHA",),("qPHA","YPO4","KSS_PAO")):
    fit,_=R.calibration_check(b,free); ix=b.species_index; cond=aquakin.SpatialConditions.uniform(1,T=293.15)
    P=np.array(R.ANAEROBIC_PO4); S=np.array(R.ANAEROBIC_SCOD)
    def res(x):
        p=setp(b,free,x); g=lambda t:solve(b,R.anaerobic_start(b),np.asarray(t)-R.DOSE_TIME,p,cond)
        c1,c2=g(P[:,0]),g(S[:,0]); return np.r_[(c1[:,ix["SPO4"]]-P[:,1])/1.5,(c2[:,ix["SS"]]+c2[:,ix["SI"]]-S[:,1])/1.7]
    analyse("rieger "+",".join(free),fit,res,fv(fit,b,free),free,bn(fit))
if not which or "D" in which:
    fit=D.calibrate_anaerobic(b); ix=b.species_index; free=D.CALIBRATION_FREE; cond=aquakin.SpatialConditions.uniform(1,T=T.SMOLDERS_T)
    def res(x,split=False):
        o=[]; p=setp(b,free,x)
        for srt in (5,8,20):
            pl=D.anaerobic_plateau(srt,"PO4")[0]
            for nm,s,sg in (("Ac","SS",.05*T.ACETATE_FED),("PO4","SPO4",.05*pl)):
                d=np.array([q for q in T.SMOLDERS[srt][nm] if 0<q[0]<=T.SMOLDERS_ANAEROBIC]); d=d[np.argsort(d[:,0])]; o.append((solve(b,D.smolders_start(b,srt),d[:,0],p,cond)[:,ix[s]]-d[:,1])/sg)
        return o if split else np.concatenate(o)
    x=fv(fit,b,free); analyse("smolders biop",fit,res,x,free,bn(fit))
    if own: print("   rms per cycle, channel",[round(float(np.sqrt(np.mean(q**2))),2) for q in res(np.array(x),True)])
if not which or "K" in which:
  for nm in ("fig2_left","fig2_right","fig3"):
    fit,_=K.calibration_check(a3,nm); c=K.CALIBRATION_CASES[nm]; d=np.array(c["data"]); keep=d[:,0]>c["pulse"]
    for lo,hi in c["excluded"]: keep&=~((d[:,0]>lo)&(d[:,0]<hi))
    d=d[keep]; free=list(c["free"]); ics=list(c["start"]); cond=aquakin.SpatialConditions.uniform(1,T=293.15); base=K.koch_parameters(a3,c["T"],c["base"]); C00=a3.concentrations({**dict.fromkeys(a3.species,0.),"SO2":K._EXCESS,"SNH4":20.,"SALK":.005,"XH":c["XH"],**c["start"]}); i=a3.species_index["SO2"]
    def res(x):
        p=setp(a3,free,x[:len(free)],base); C0=C00
        for s,v in zip(ics,x[len(free):]): C0=C0.at[a3.species_index[s]].set(v)
        C=solve(a3,C0,d[:,0]-c["pulse"],p,cond); return np.array([-float(a3.dCdt(q,p,cond.fields,0)[i]) for q in jnp.asarray(C)])/c["authors_rms"]-d[:,1]/c["authors_rms"]
    analyse("koch "+nm,fit,res,fv(fit,a3,free)+[float(fit.C0_fitted[0][a3.species_index[s]]) for s in ics],free+ics,bn(fit))
if not which or "W" in which:
    fit=W.calibrate_fig_3_11(w); free=list(W.FIG_3_11_BOUNDS); cond=aquakin.SpatialConditions.uniform(**W.FLASK); arr={k:jnp.asarray([v]) for k,v in W.FLASK.items()}; ox=w.species_index["S_O"]
    def res(x,split=False):
        o=[]; p=setp(w,free,x)
        for n,cu in W.FIG_3_11.items():
            t,y=np.array(cu).T; C=jnp.asarray(solve(w,W.wastewater(w,**W.FIG_3_11_FRACTIONS[n]),t/24.,p,cond)); o.append((-np.array([float(w.dCdt(q,p,arr,0)[ox]) for q in C])/24.-y)/W.FIG_3_11_READING[n])
        return o if split else np.concatenate(o)
    x=fv(fit,w,free); analyse("sewer",fit,res,x,free,bn(fit))
    if own: print("   rms per curve",[round(float(np.sqrt(np.mean(q**2))),2) for q in res(np.array(x),True)])
if not which or "T" in which:
  for kind,srt in (("ac",5),("ac",20),("aer",5),("aer",8),("aer",20),("anox",8),("anox",14)):
    if kind=="ac":
        fit=T.calibrate_acetate(tu,srt); t,y=T._series(f"smolders-{srt}d","Ac",1e-6,T.SMOLDERS_ANAEROBIC); free=("qAc",); cond=aquakin.SpatialConditions.uniform(1,T=T.SMOLDERS_T)
        res=lambda x:(solve(tu,T._smolders_start(tu,srt),t,setp(tu,free,x),cond)[:,tu.species_index["SA"]]-y)
        analyse(f"tud acetate {srt} (sd*f is the answer: noise estimated)",fit,res,fv(fit,tu,free),free); continue
    aer=kind=="aer"; case=("smolders" if aer else "kuba")+f"-{srt}d"
    fit,pl,y0,times,obs=T.calibrate_aerobic(tu,srt) if aer else T.calibrate_anoxic(tu,srt,T.KUBA_T[0]); free=T.AEROBIC_FIT if aer else T.ANOXIC_FIT; ch=T.AEROBIC_CHANNELS if aer else T.ANOXIC_CHANNELS
    sg=np.array([.05*T._plateau(case,"PHB"),.05*T._plateau(case,"PO4"),.5]) if aer else np.array([.05*T._plateau(case,"PO4"),.05*np.nanmax(obs[:,1]),.05*T._plateau(case,"PHB")]); span=(T.SMOLDERS_ANAEROBIC,T.SMOLDERS_END) if aer else (T.KUBA_ANAEROBIC,T._cycle_end(T.KUBA)); ok=np.isfinite(obs); base=pl.default_parameters()
    def res(x):
        p=base
        for n,v in zip(free,x): p=p.at[pl.parameter_index("asm2d_tud."+n)].set(v)
        s=pl.solve(span,t_eval=jnp.asarray(times),params=p,y0=y0,rtol=1e-9,atol=1e-9); M=np.column_stack([np.asarray(s.C_named("tank" if aer else "sbr",q)) for _,q in ch]); return ((M-obs)/sg)[ok]
    analyse("tud "+case,fit,res,[fit.params_named["asm2d_tud."+n] for n in free],free,bn(fit))
