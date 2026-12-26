from lib import *
import re
from aquakin.schema.loader import shipped_model_names, shipped_model_data
from aquakin.core.rate_inputs import *
rng=np.random.default_rng(7)
Rg=8.314462618
def tr(s): 
    s=re.sub(r"\[([^\]]+)\]",lambda m:f"C[{m.group(1).strip()!r}]",s)
    return re.sub(r"\{(\w+)\}",lambda m:f"c[{m.group(1)!r}]",s)
def ratio(a,b): return a/b if b!=0 else 0.0
def evalmodel(d,C,par,cond):
    C0=dict(C)
    if d.get("clip_negative_states"): C={k:max(v,0.) for k,v in C.items()}
    Tcel=[c for c in d.get("conditions",[]) if c["name"]=="T"]; cel=bool(Tcel) and "c" in Tcel[0].get("units","").lower()
    F=dict(monod=lambda x,k:ratio(x,k+x),monod_inh=lambda x,k:ratio(k,k+x),monod_ratio=lambda a,b,k:ratio(a,k*b+a),monod_inh_ratio=lambda a,b,k:ratio(k*b,k*b+a),
      safe_div=ratio,exp=math.exp,log=lambda x:math.log(x) if x>0 else -math.inf,sqrt=lambda x:math.sqrt(max(x,0)),min=min,max=max,
      pH_switch=lambda pk:1/(1+10**(cond["pH"]-pk)),
      pH_inhibit=lambda ll,ul:(lambda n,hc:hc**n/( (10**-cond["pH"])**n+hc**n))(3/(ul-ll),10**(-(ul+ll)/2)),
      arrhenius=lambda A,Ea:A*math.exp(-Ea/(Rg*(cond["T"]+(273.15 if cel else 0)))))
    def corrected(name,spec,val,look):
        t=spec.get("temperature")
        if not t: return val
        th=t["theta"]; th=look(th) if isinstance(th,str) else th
        return val*th**(cond[t.get("condition","T")]-t["ref_T"])
    G={n:par[n] for n in d.get("parameters",{})}
    Gc={n:corrected(n,s,par[n],lambda x:par[x]) for n,s in d.get("parameters",{}).items()}
    out={s["name"]:0.0 for s in d["species"]}; rates=[]
    exprs=d.get("expressions",{}) or {}
    for r in d["reactions"]:
        L={n:par[r["name"]+"."+n] for n in r.get("parameters",{})}
        Lc={n:corrected(n,s,L[n],lambda x,L=L:L[x] if x in L else par[x]) for n,s in r.get("parameters",{}).items()}
        class NS(dict):
            def __missing__(self,k):
                if k in Lc: return Lc[k]
                if k in Gc: return Gc[k]
                return eval(tr(str(exprs[k]).replace("\n"," ")),{"__builtins__":{}},self)
        ns=NS(F); ns["C"]=C; ns["c"]=cond
        rate=eval("("+tr(str(r["rate"]).replace("\n"," "))+")",{"__builtins__":{}},ns)
        st={s:(float(v) if not isinstance(v,str) else eval(v,{"__builtins__":{}},{**G,**L})) for s,v in r["stoichiometry"].items()}
        rates.append(rate)
        lim=d.get("positivity_limiter"); fac=1.0
        if lim is not None:
            thr=lim.get("threshold",1e-3)
            for s,v in st.items():
                if s in lim.get("exclude",[]): continue
                if (rate>=0 and v<0) or (rate<0 and v>0):
                    t=lim.get("thresholds",{}).get(s,thr); fac=min(fac,min(max(C0[s]/max(C0[s],t),0),1))
        for s,v in st.items(): out[s]+=v*rate*fac
    return out,rates
if __name__=="__main__":
  for n in shipped_model_names():
    try:
        d=shipped_model_data(n); m=aquakin.load_model(n)
        if d.get("precipitation"):
            if any(mi.get("mode")!="equilibrium" and "rate_constant" in mi for mi in d["precipitation"]["minerals"]):
                rx=d.setdefault("reactions",[]) or []
                for mi in d["precipitation"]["minerals"]:
                    if mi.get("mode")=="equilibrium" or "rate_constant" not in mi: continue
                    st={}
                    for ion in mi["ions"]:
                        if "species" in ion:
                            st[ion["species"]]=st.get(ion["species"],0)-ion["count"]*ion.get("molar_mass",1)/mi.get("solid_molar_mass",ion.get("molar_mass",1))
                    st[mi["solid"]]=1
                    rx=rx+[dict(name=mi["name"]+"_precipitation",rate=f"k*[{mi['solid']}]*{{R_{mi['name']}}}",parameters={"k":mi["rate_constant"]},stoichiometry=st)]
                d["reactions"]=rx
        worst=0; wn=None; sv=0
        for trial in range(12):
            base=np.asarray(m.default_concentrations()); 
            C=np.where(base>0,base,np.abs(base).max()*.1)*10**rng.uniform(-3,1.2,len(base))
            if trial%4==1: C[rng.integers(0,len(C),4)]=0
            if trial%4==2: C[rng.integers(0,len(C),3)]*=-1e-3
            p=np.asarray(m.default_parameters())*rng.uniform(.97,1.03,m.n_params) if trial>0 else np.asarray(m.default_parameters())
            cd={}
            for c in d.get("conditions",[]) or []:
                v=float(c.get("default",0)); cd[c["name"]]=v+rng.uniform(-10,10) if c["name"]=="T" else v*rng.uniform(.95,1.05)
            conds=m.default_conditions().with_(**cd) if cd else m.default_conditions()
            f=conds.fields
            full={k:float(v[0]) for k,v in (m._augment_conditions(jnp.maximum(C,0) if m.clip_negative_states else jnp.asarray(C),jnp.asarray(p),f,0) if m.derived_condition_fn else f).items()}
            ref,rr=evalmodel(d,dict(zip(m.species,map(float,C))),dict(zip(m.parameters,map(float,p))),full)
            got=np.asarray(m.dCdt(jnp.asarray(C),jnp.asarray(p),f,0)); ref=np.array([ref[s] for s in m.species])
            S=np.abs(np.asarray(m.compute_stoich(jnp.asarray(p)))).T@np.abs(np.asarray(rr))+1e-300
            e=np.abs(got-ref)/S; 
            if np.nanmax(e)>worst: worst=np.nanmax(e); wn=(trial,m.species[int(np.nanargmax(e))])
            if not np.isfinite(got).all(): wn=("nonfinite",trial)
            # scalar vs vector
            r1=np.asarray(m.rates(jnp.asarray(C),jnp.asarray(p),f,0)); k=m._rate_kernel; m._rate_kernel=None
            r2=np.asarray(m.rates(jnp.asarray(C),jnp.asarray(p),f,0)); m._rate_kernel=k
            sv=max(sv,np.max(np.abs(r1-r2)/(np.abs(r2)+1e-300)))
        print(f"{n:45s} worst rel err {worst:.2e} {wn} scalar-vs-kernel {sv:.1e}",flush=True)
    except Exception as e: traceback.print_exc()
