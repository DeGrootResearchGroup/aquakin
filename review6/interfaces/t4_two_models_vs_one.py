"""Four tanks with a big recycle. Tanks 2,3 on asm1_ammonia_limitation with KNH_H=1e-9 (so its rates
are asm1's) against all-asm1. RIGHT = the one-model plant: states, gradient, sensitivity, mass balance."""
import numpy as np, aquakin, jax, jax.numpy as jnp, warnings
from aquakin.plant import UnitScalingTranslator, MixerUnit, RatioSplitter, IdealClarifier
a=aquakin.load_model("asm1"); b=aquakin.load_model("asm1_ammonia_limitation")
feed=dict(SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,XB_A=1.,SNH=31.56,SND=6.95,XND=10.59,SALK=7.,SO=0.,SNO=0.)
def build(two):
    ms=[a,b,b,a] if two else [a]*4
    mm=b if two else a
    p=aquakin.Plant("p",time_unit="d")
    p.add_unit(MixerUnit("mix",model=a,input_port_names=["f","ir"]))
    for i,m in enumerate(ms):
        p.add_unit(aquakin.CSTRUnit(f"t{i}",m,volume=500.,input_port_names=["in"],conditions={"T":293.15},aeration=aquakin.Aeration(kla=[0,120.,120.,60.][i])))
    p.add_unit(MixerUnit("m2",model=mm,input_port_names=["f","ir2"]))
    p.add_unit(RatioSplitter("sp",model=a,output_port_ratios={"rec":.6,"rec2":.2,"out":.2}))
    def c(s,d,x,y): p.connect(s,d,translator=None if x is y else UnitScalingTranslator(x,y))
    p.add_influent("f",a.influent(feed,Q=1000.),to="mix.f")
    c("mix","t0",a,a); c("t0","m2.f",a,mm); c("m2","t1",mm,ms[1]); c("t1","t2",ms[1],ms[2]); c("t2","t3",ms[2],a); c("t3","sp",a,a); c("sp.rec","mix.ir",a,a); c("sp.rec2","m2.ir2",a,mm)
    return p
def pv(p,over):
    ix=p._plant_param_index(); v=np.asarray(p.default_parameters()).copy()
    for k,x in over.items():
        for full,i in ix.items():
            if full.split(".",1)[1]==k and full.startswith("asm1"): v[i]=x
    return jnp.asarray(v)
P1,P2=build(False),build(True)
R={}
for lab,p in(("one",P1),("two",P2)):
    over={"KNH_H":1e-9}
    s=p.solve(t_span=(0,8),t_eval=np.linspace(0,8,81),params=pv(p,over))
    st=p._split_state(s.state[-1])
    R[lab]=np.concatenate([np.asarray(st[f"t{i}"]) for i in range(4)])
    mb=p.mass_balance(s,params=pv(p,over)) if True else None
    print(lab,{q:(round(mb[q].inflow),round(mb[q].outflow),round(mb[q].relative_imbalance,5)) for q in("COD","N")})
    ix=p._plant_param_index()
    def f(x):
        v=pv(p,over)
        for k in ix:
            if k.startswith("asm1") and k.endswith(".muA"): v=v.at[ix[k]].set(x)
        z=p.solve(t_span=(0,8),t_eval=jnp.asarray([8.]),params=v)
        return p._split_state(z.state[-1])["t3"][a.species_index["SNH"]]
    g=float(jax.grad(f)(0.8)); fd=(float(f(.8+1e-3))-float(f(.8-1e-3)))/2e-3
    print(lab,"grad muA",g,"fd",fd)
    ss=p.steady_state(params=pv(p,over)); st=p._split_state(ss.state); R[lab+"ss"]=np.concatenate([np.asarray(st[f"t{i}"]) for i in range(4)])
print("max diff solve",np.abs(R["one"]-R["two"]).max(),"steady",np.abs(R["oness"]-R["twoss"]).max())
