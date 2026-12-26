from common import *
import warnings
def mk(nm,rate,u,extra,tr): return load(f"""
model: {{name: {nm}, version: "1.0", description: "x", references: []}}
species: [{{name: A, units: mg/L}},{{name: B, units: mg/L}}]
conditions: [{{name: T, units: K, default: 293.15}}]
reactions:
  - name: r
    rate: "{rate}"
    parameters: {{k: {{value: 0.1, units: "{u}", transform: {tr}}}{extra}}}
    stoichiometry: {{A: -1, B: +1}}
""")
m1=mk("first","k*[A]","s-1","","positive_log"); m2=mk("mm","k*[A]*[A]*q","L/mg/s",", q: {value: 1.0, units: \"-\", transform: none}","positive_log")
r1,r2=tight(m1),tight(m2)
C0=np.array([1.,.3]); t=np.linspace(.2,3,9); rng=np.random.default_rng(1)
A=np.exp(-.3*t); Y=np.stack([A,1.3-A],1)+rng.normal(size=(9,2))*[.01,.02]
def y(i,k,C0,t):
    a=C0[0]*np.exp(-k*t) if i==0 else C0[0]/(1+k*C0[0]*t); return a
def obs(a,C0,kind): return {"A":a[:,None],"AB":np.stack([a,C0.sum()-a],1),"fn":(a*(C0.sum()-a))[:,None]}[kind]
prod=lambda C,p: C[0]*C[1]
worst=0
import aquakin.integrate.experiment_design as ed, aquakin.integrate.discrimination as dd
_o=ed._slsqp_design
def spy(vg,x0,*a,**k):
    log=[]
    def w(x):
        log.append(np.array(x))
        try: v,g=vg(x)
        except Exception:
            print("CRASH at x",np.round(x,6),"history",len(log)); [print("   ",np.round(q,6)) for q in log[-4:]]; raise
        if not np.isfinite(float(v)) or not np.isfinite(np.asarray(g)).all(): print("NONFINITE",v,g,x)
        return v,g
    return _o(w,x0,*a,**k)
dd._slsqp_design=spy
for kind,sig,fic,crit in [("A",.01,0,"buzzi_ferraris"),("AB",[.01,.02],0,"buzzi_ferraris"),("AB","estimate",0,"buzzi_ferraris"),("AB",[.01,.02],1,"buzzi_ferraris"),("fn",.01,0,"buzzi_ferraris"),("AB",[.01,.02],0,"hunter_reiner")]:
    ob={"A":Y[:,:1],"AB":Y,"fn":Y[:,:1]*Y[:,1:]}[kind]
    kw=dict(loss="nll",sigma=sig if sig=="estimate" else jnp.asarray(sig),optimizer=aquakin.OptimizerConfig(n_starts=1))
    if kind=="fn": kw["observation_fn"]=prod
    else: kw["observed_species"]=list(kind)
    if fic: kw["free_ic"]=aquakin.FreeICConfig(["A"]); kw["laplace"]=aquakin.LaplaceConfig(include_ic=True)
    f1=aquakin.calibrate(r1,jnp.asarray(C0),jnp.asarray(ob),jnp.asarray(t),["r.k"],**kw); f2=aquakin.calibrate(r2,jnp.asarray(C0),jnp.asarray(ob),jnp.asarray(t),["r.k"],**kw)
    ks=[float(f.params_named["r.k"]) for f in(f1,f2)]; no=ob.shape[1]
    if sig=="estimate": s=np.sqrt((np.asarray(f1.sigma_estimate)**2+np.asarray(f2.sigma_estimate)**2)/2)
    else: s=np.broadcast_to(sig,(no,))
    def T(exs):
        d=[];V=[];S=[];J=[[],[]]
        for c,tt,mask in exs:
            ys=[obs(y(i,ks[i],c,tt),c,kind) for i in(0,1)]; M=np.ones_like(ys[0],bool) if mask is None else np.broadcast_to(mask,ys[0].shape)
            d.append((ys[0]-ys[1])[M]); S.append(np.broadcast_to(s**2,M.shape)[M])
            for i in(0,1):
                h=1e-5; J[i].append(((obs(y(i,ks[i]*np.exp(h),c,tt),c,kind)-obs(y(i,ks[i]*np.exp(-h),c,tt),c,kind))/2/h)[M])
        d=np.concatenate(d); W=2*np.diag(np.concatenate(S))
        if crit!="hunter_reiner":
            for i,f in enumerate((f1,f2)): j=np.concatenate(J[i]); W=W+np.outer(j,j)*float(f.posterior_cov[0,0])
        return d@np.linalg.solve(W,d)
    cands=[(C0,np.array([1.,2,3]),None),(np.array([2.,.1]),np.array([5.,10,20]),None),(np.array([2.,.1]),np.array([5.,10,20]),np.array([[1],[0],[1]],bool)),(np.array([.5,0.2]),np.array([8.,30.]),None)]
    ex=[aquakin.Experiment(jnp.asarray(c),jnp.asarray(tt/60),1.,time_unit="min",mask=mk) for c,tt,mk in cands]
    rk=aquakin.rank_discrimination((r1,f1),(r2,f2),ex,criterion=crit)
    got={c.index:c.value for c in rk}; ref=[T([c]) for c in cands]
    e=max(abs(got[i]/ref[i]-1) for i in range(4)); 
    try: o=aquakin.optimize_discrimination((r1,f1),(r2,f2),[ex[0],ex[3]],criterion=crit,design=aquakin.DesignConfig(time_bounds=(.1/60,40/60),min_spacing=.5/60,initial_bounds={(1,"A"):(.1,3.)}))
    except Exception as x: print(kind,sig,fic,crit,'rank err %.1e'%e,'OPT ERR',type(x).__name__); continue
    of=T([(np.asarray(x.C0),np.asarray(x.t_obs)*60,None) for x in o.experiments]); i0=T([cands[0],cands[3]])
    print(kind,sig,fic,crit,"rank err %.1e order ok %s; optimum %.6g ref %.6g init %.6g ref %.6g"%(e,[c.index for c in rk]==list(np.argsort(ref)[::-1]),o.value,of,o.initial_value,i0),np.round(ref,3),[np.round(np.asarray(x.t_obs)*60,2) for x in o.experiments],o.experiments[1].C0)
