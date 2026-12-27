"""One activated sludge plant, its two tanks, clarifier+splitter and feed each in a model of their own units. RIGHT: the all-g/m3 plant, itself checked by hand sums."""
import sys,json,warnings; warnings.simplefilter("ignore")
import aquakin; print(aquakin.__file__,flush=True); from flat import flat; import numpy as np,jax.numpy as jnp; from aquakin import *; from aquakin.plant import *; from aquakin.plant import Plant
from aquakin.schema.loader import shipped_model_data
from tests.model_variants import compiled,with_amounts_in_smaller_units as mg,with_rates_on_another_clock as clk
D=shipped_model_data("asm1"); g=load_model("asm1"); MG=compiled(mg(D)); MC=compiled(mg(D,"COD")); H=compiled(clk(D,"h")); MH=compiled(clk(mg(D),"h")); AL=load_model("asm1_ammonia_limitation"); ALM=compiled(mg(shipped_model_data("asm1_ammonia_limitation")))
cv=lambda m:jnp.asarray([conversion_factor(g.species_units[s],m.species_units[s]) for s in g.species])
F=g.concentrations(dict(SS=70.,XS=200.,XI=50.,SI=30.,SNH=30.,SND=7.,XND=10.,XB_H=28.,SALK=7.),base="zero")
def plant(m1,m2,mc,mf,u="d"):
    k=1. if u=="d" else 1/24.; T={"T":293.15}; P=Plant("w",time_unit=u); so=float(cv(m2)[g.species_index["SO"]])
    P.add_unit(CSTRUnit("a1",m1,1000.,["in","ras"],conditions=T)); P.add_unit(CSTRUnit("a2",m2,2000.,["in"],conditions=T,aeration=Aeration(kla=200.*k,do_sat=8.*so)))
    P.add_unit(IdealClarifier("clarifier",mc,underflow_Q=6000.*k)); P.add_unit(SetpointSplitter("underflow_split",mc,output_port_flows={"waste":80.*k},remainder_port="ras"))
    P.add_influent("feed",InfluentSeries(t=jnp.array([0.,100.]),Q=jnp.full(2,5000.*(1 if mf.time_unit=="d" else 1/24.)),C=jnp.stack([F*cv(mf)]*2),model=mf),to="a1.in")
    P.connect("a1.out","a2.in"); P.connect("a2.out","clarifier.inlet"); P.connect("clarifier.underflow","underflow_split.in"); P.connect("underflow_split.ras","a1.ras")
    for a,b in(("effluent","clarifier.overflow"),("wastage","underflow_split.waste"),("ras","underflow_split.ras")): P.register_stream(a,b)
    return P
def fig(P,u):
    k=1. if u=="d" else 24.; o={}; s=P.solve((0.,8*k),t_eval=jnp.linspace(0,8*k,33),rtol=1e-9)
    def put(n,f):
        try: o.update(flat(f(),n))
        except Exception as e: o[n]=type(e).__name__+": "+str(e)[:200]
    put("evaluate",lambda:P.evaluate(s,settings=EvaluationSettings(indices=True,limits=(Limit("effluent","TSS",10.),Limit("effluent","BOD",10.),Limit("effluent","TKN",4.)))) ); put("sludge BOD",lambda:sludge_metrics(P,s)); put("sludge COD",lambda:sludge_metrics(P,s,substrate="COD")); put("age",lambda:P.sludge_age(s)); put("balance",lambda:mass_balance(P,s))
    e=P.stream(s,"effluent"); put("avg",lambda:effluent_averages(e)); put("eqi",lambda:effluent_quality_index(e))
    if hasattr(e,"reading"):
        for q in("TSS","COD","BOD","TKN","NOx","TN"): put("reading "+q,lambda:e.reading(q)); put("load "+q,lambda:e.load(q))
    # by hand, in g/m3, from the tanks and streams
    G=lambda st:np.asarray(st.C)/np.asarray(cv(st.model)); ix=g.species_index; sol=["XI","XS","XB_H","XB_A","XP"]; tss=lambda C:.75*C[:,[ix[x] for x in sol]].sum(1); av=lambda y:float(np.trapezoid(y,np.asarray(s.t)))/float(s.t[-1]-s.t[0])
    inv=sum(v*tss(G(P.stream(s,f"{n}.out"))) for n,v in(("a1",1000.),("a2",2000.))); w=P.stream(s,"wastage"); rate=np.asarray(w.Q)*k*tss(G(w))+np.asarray(e.Q)*k*tss(G(e)); C=G(e); q=np.asarray(e.Q)*k
    bodf=.65*(270.+.92*28.); codf=378.; o["HAND"]=[av(inv)/1000,av(np.asarray(w.Q)*k*tss(G(w)))/1000,av(inv)/av(rate),5000*bodf/av(inv),5000*codf/av(inv),av(C[:,[ix[x] for x in("SI","SS",*sol)]].sum(1))]
    return o
R=None; out={}
for n,(a,u) in {"all g":((g,g,g,g),"d"),"feed mg":((g,g,g,MG),"d"),"settler mg":((g,g,MG,g),"d"),"tank 2 mg":((g,MG,g,g),"d"),"tank1 mgCOD, settler mg":((MC,g,MG,g),"d"),"each its own":((MG,g,MC,MG),"d"),"feed per hour":((g,g,g,H),"d"),"hour plant, mixed":((g,MH,MG,H),"h"),"hour plant g":((g,g,g,g),"h"),"tanks of two models":((g,AL,g,g),"d"),"two models, 2nd mg":((g,ALM,g,g),"d")}.items():
    try: o=fig(plant(*a,u),u)
    except Exception as e: print("##",n,type(e).__name__,str(e)[:300]); continue
    f=lambda v:np.array([x if isinstance(x,float) else float.fromhex(x) for x in v])
    if n=="all g":
        R=o; print("hand [inventory kg? ,waste, SRT, F:M BOD, F:M COD, eff COD]",np.round(o["HAND"],5)); print({k:(np.round(f(v)[:2],5).tolist() if isinstance(v,list) else v[:150]) for k,v in o.items() if k.split(".")[0] in("sludge BOD","sludge COD","age","avg","eqi")})
    if n=="tanks of two models": R=o; print("(reference is now this one)")
    print("##",n,flush=True)
    for k in sorted(set(R)|set(o)):
        a,b=R.get(k),o.get(k)
        if a==b: continue
        if isinstance(a,list) and isinstance(b,list) and len(a)==len(b):
            x,y=f(a),f(b); d=np.max(np.abs(x-y)/np.maximum(np.abs(x),1e-6*max(np.abs(x).max(),1e-9)))
            if d>2e-5: print("   ",k,f"rel {d:.2g}",x[-1],y[-1])
        elif "note" not in k and ".units" not in k: print("   ",k,"| ref",str(a)[:120],"| got",str(b)[:160])
