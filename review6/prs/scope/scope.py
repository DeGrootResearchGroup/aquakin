"""Default solver on shipped models when an exhausted species or mineral comes back. Error of the default solve in its own tolerances against two tight references."""
from common import *
from aquakin.plant import *
from aquakin.plant import Plant
from aquakin.plant.influent import InfluentExpression
bad=[]; N=[0]
def judge(n,f,rts=((1e-4,None),(1e-6,None),(1e-4,1e-3),(1e-6,1e-3)),atf=None):
    """f(rtol,atol,persistent)->(times x states); atf(rtol)->default atol"""
    base=np.asarray(atf(1e-6)); r1=go(lambda:f(1e-10,base*1e-4,False)); 
    if r1[0] is None: r1=go(lambda:f(1e-9,base*1e-3,True))
    r2=go(lambda:f(1e-8,base*1e-2,True))
    if r1[0] is None: print(f"{n:58} no reference: {r1[1]}",flush=True); return
    for rt,at in rts:
        N[0]+=1; a=np.asarray(atf(rt)) if at is None else at; y=go(lambda:f(rt,at,False))
        if y[0] is None: print(f"{n:58}{rt:.0e} {at} FAIL {y[1]}",flush=True); continue
        e=err(y[0],r1[0],rt,a); i,j=np.unravel_index(np.argmax(e),e.shape); q=err(r2[0],r1[0],rt,a).max() if r2[0] is not None else np.nan
        flag=" <<<<<<" if e.max()>10 and not q>e.max()/3 else ""
        if flag: bad.append(n)
        print(f"{n:58}{rt:.0e} {str(at):6} max {e.max():9.3g} rms {np.sqrt((e**2).mean()):8.2g} at t#{i} state {j} got {y[0][i,j]:.4g} right {r1[0][i,j]:.4g} (refs differ {q:.2g}) {y[1]}{flag}",flush=True)
def tank(m,exprs,T,te,Q,V=100.,unit="d",cond={}):
    P=Plant("p",time_unit=unit); c={k:float(v[0]) for k,v in m.default_conditions().fields.items()}; c.update(cond)
    P.add_unit(CSTRUnit("t",model=m,volume=V,input_port_names=["i"],conditions=c)); P.add_influent("f",InfluentExpression(m,Q=str(Q),composition=exprs),to="t.i"); te=jnp.asarray(te)
    y0=jnp.asarray(m.concentrations({k:0. for k in m.species if k[0]=="S" and k not in("S_IC","S_NH")},base="defaults")) if m.species[0][0]=="S" else m.default_concentrations()*0.
    pr=P.default_parameters()
    f=lambda rt,at,per:P.solve((0.,T),te,pr,y0=y0,rtol=rt,atol=at,integrator=IC(max_steps=60000,persistent_newton=per)).state
    s=P.solve((0.,T*1e-6),jnp.asarray([T*1e-6]),pr,y0=y0); a=lambda rt:P._default_atol(y0,atol_factor=rt); return f,a
def metal():
    for name in("precipitation_metal_phosphate_bounded","precipitation_metal_phosphate"):
        m=load_model(name); te=np.linspace(2,20,37)
        for lab,ex in {"PO4 rises past Fe":{"S_Fe3":"2.0","S_PO4":"1.0+0.5*max(t-5,0)"},"Fe rises past PO4":{"S_PO4":"2.0","S_Fe3":"1.0+0.5*max(t-5,0)"},"Al rises, PO4 fixed":{"S_PO4":"2.0","S_Al":"0.5+0.5*max(t-5,0)"},
          "PO4 pulse":{"S_Fe3":"2.0","S_PO4":"0.5+6*step(sin(t)-0.5)"},"Fe off then on":{"S_PO4":"2.0","S_Fe3":"3.0*step(cos(0.5*t))"},"trace Fe rises":{"S_PO4":"1.0","S_Fe3":"1e-4*max(t-5,0)"}}.items():
            for pH in(6.,7.5): f,a=tank(m,ex,20.,te,50.,cond={"pH":pH}); judge(f"{name[14:]} {lab} pH{pH}",f,atf=a)
def struv():
    m=load_model("precipitation_struvite_calcite"); te=np.linspace(1,30,30)
    B={"S_NH":"70","S_IC":"72"}
    for lab,ex in {"dissolves and returns":{"S_Mg":"5*step(cos(0.4*t))","S_PO4":"4*step(cos(0.4*t))","S_Ca":"1",**B},"Mg rises past PO4":{"S_PO4":"3","S_Mg":"1+0.5*max(t-8,0)","S_Ca":"0",**B},"Ca appears late":{"S_PO4":"1","S_Mg":"1","S_Ca":"0.3*max(t-8,0)",**B}}.items():
        f,a=tank(m,ex,30.,te,50.); judge(f"struvite {lab}",f,atf=a)
def ozone():
    m=load_model("ozone_bromate"); te=np.linspace(60,3600,40)
    for lab,ex in {"O3 dose rises from 0":{"Br-":"1e-6","C_T":"1e-3","O3":"1e-8*max(t-600,0)"},"O3 on and off":{"Br-":"1e-6","C_T":"1e-3","O3":"5e-5*step(sin(0.004*t))"},"Br- appears late":{"O3":"5e-5","C_T":"1e-3","Br-":"1e-9*max(t-900,0)"}}.items():
        f,a=tank(m,ex,3600.,te,1.,V=300.,unit="s"); judge(f"ozone {lab}",f,atf=a,rts=((1e-4,None),(1e-6,None),(1e-6,1e-12),(1e-4,1e-3)))
    m=load_model("uv_h2o2")
    for lab,ex in {"H2O2 rises from 0":{"target":"1e-7","H2O2":"1e-7*max(t-600,0)"},"target pulses":{"H2O2":"1e-4","target":"1e-7*step(sin(0.004*t))"}}.items():
        f,a=tank(m,ex,3600.,te,1.,V=300.,unit="s"); judge(f"uv {lab}",f,atf=a,rts=((1e-4,None),(1e-6,None),(1e-6,1e-12)))
def batch():
    g=np.random.default_rng(4)
    for n,k in(("precipitation_metal_phosphate_bounded",12),("precipitation_metal_phosphate",12),("precipitation_struvite_calcite",6),("ozone_bromate",8),("uv_h2o2",6),("asm2d_chemp",5)):
        m=load_model(n); d=np.asarray(m.default_concentrations()); T=600. if m.time_unit=="s" else 5.; te=jnp.asarray(T*np.array([1e-4,1e-3,.01,.05,.2,.5,1.])); p=m.default_parameters()
        for i in range(k):
            C=d*10**g.uniform(-2,1,d.size); C[g.random(d.size)<.25]=0.
            if "metal" in n: C[1]=g.choice([0.,3.])*g.random()
            c=m.default_conditions(); 
            if "pH" in c.fields: c=c.with_(pH=float(g.uniform(5.5,8.5)))
            C=jnp.asarray(C); f=lambda rt,at,per:BatchReactor(m,c,settings=SolverSettings(rtol=rt,atol=at,integrator=IC(max_steps=60000,persistent_newton=per))).solve(C,(0.,T),te,params=p).C
            judge(f"batch {n[:34]} #{i}",f,atf=lambda rt:BatchReactor(m,c,settings=SolverSettings(rtol=rt)).atol,rts=((1e-4,None),(1e-6,None),(1e-4,1e-3)) if T<100 else ((1e-4,None),(1e-6,None)))
if __name__=="__main__":
  for a in sys.argv[1:]: globals()[a]()
  print("SCOPE",sys.argv[1:],"solves",N[0],"silently >10 tolerances off:",len(bad),sorted(set(bad)))
