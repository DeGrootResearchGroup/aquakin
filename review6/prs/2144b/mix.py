"""Many plants on d/h/s clocks: ff & S (staggered) vs a tight default solve and the simultaneous corrector."""
from common import *
from aquakin.plant import Plant
sys.path.insert(0,'/tmp/claude-0/s/258095737608/scratchpad/pr/main')
R=np.random.default_rng(0)
DAY={"d":1.,"h":24.,"min":1440.,"s":86400.}
def fbrecycle(unit,PI=True):
    m=aquakin.load_model("asm1"); f=DAY[unit]; P=Plant("x",time_unit=unit)
    sol=[s for s,ph in m.species_phases.items() if ph=="particulate"]
    P.add_unit(CSTRUnit("anox",model=m,volume=1000.,input_port_names=["i","ras","ir"],conditions={"T":293.15}))
    P.add_unit(CSTRUnit("aer",model=m,volume=1500.,input_port_names=["i"],conditions={"T":293.15},aeration=Aeration(do_setpoint=2.,Kp=25.,Ti=.02*f if False else .02,Tt=.01,kla_offset=100.,kla_max=360.) if PI else Aeration(kla=150.)))
    P.add_unit(RatioSplitter("ir",m,{"back":.6,"fwd":.4})); P.add_unit(IdealClarifier("cl",m,underflow_Q=1500.,particulate_species=sol)); P.add_unit(RatioSplitter("w",m,{"waste":.03,"ras":.97}))
    P.connect("anox.out","aer.i"); P.connect("aer.out","ir"); P.connect("ir.back","anox.ir"); P.connect("ir.fwd","cl"); P.connect("cl.underflow","w"); P.connect("w.ras","anox.ras")
    t=np.linspace(0,2,193); C=np.zeros((193,m.n_species))
    base=dict(SI=30.,SS=69.,XI=51.,XS=202.,XB_H=28.,SNH=31.,SND=7.,XND=10.6,SALK=7.)
    for k,v in base.items(): C[:,m.species_index[k]]=v*(1+.3*np.sin(2*np.pi*t))
    P.add_influent("f",InfluentSeries(t=jnp.asarray(t),Q=jnp.asarray(1500*(1+.4*np.sin(2*np.pi*t+1))),C=jnp.asarray(C),model=m),to="anox.i")
    y=P.initial_state(overrides={k:m.concentrations({"XB_H":2000.,"XB_A":120.,"XI":1000.,"XS":60.,"SNH":2.,"SNO":8.,"SO":1.,"SALK":4.,"SS":2.,"SI":30.},base="zero") for k in("anox","aer")}); return P,y
def step_law(unit):
    P,y=fbrecycle(unit,False); m=aquakin.load_model("asm1"); return P,y
def precip(unit,name,dose):
    from aquakin.plant import Plant
    m=aquakin.load_model(name); C=m.concentrations(dose,base="defaults"); P=Plant("p",time_unit=unit)
    pH={"pH":6.8} if "pH" in m.default_conditions().fields else {}
    for i in(1,2): P.add_unit(CSTRUnit(f"t{i}",model=m,volume=500.,input_port_names=["i"],conditions={**{k:float(v[0]) for k,v in m.default_conditions().fields.items()},**pH}))
    P.connect("t1.out","t2.i"); t=np.linspace(0,3,49); CC=np.array(C)[None,:]*(1+.5*np.sin(4*t))[:,None]
    P.add_influent("f",InfluentSeries(t=jnp.asarray(t),Q=jnp.asarray(400+0*t),C=jnp.asarray(CC),model=m),to="t1.i")
    return P,jnp.concatenate([C,C])
CASES={"recycle+PI":(lambda u:fbrecycle(u),2.),"recycle":(lambda u:fbrecycle(u,False),2.),
 "struvite":(lambda u:precip(u,"precipitation_struvite_calcite",{}),3.),"mp":(lambda u:precip(u,"precipitation_metal_phosphate",{"S_Fe3":5.,"S_PO4":4.}),3.),
 "mpb":(lambda u:precip(u,"precipitation_metal_phosphate_bounded",{"S_Fe3":5.,"S_PO4":4.}),3.),"mpbAl":(lambda u:precip(u,"precipitation_metal_phosphate_bounded",{"S_Fe3":0.,"S_PO4":3.,"S_Al":4.}),3.)}
def cmpr(a,b): return np.nan if a is None or b is None else float(np.max(np.abs(a-b)/(np.abs(b)+1e-6*np.max(np.abs(b)))))
def go(n,P,y,te,wrt=None,tight=1e-9,rts=(1e-4,1e-6,1e-8),conv=1.):
    p=P.default_parameters(); te=jnp.asarray(te); sp=(0.,float(te[-1])); k=wrt or P.parameter_names()[:2]
    ref=run(f"{n} ref",lambda:P.solve(sp,te,p,y0=y,rtol=tight,integrator=I(max_steps=100000)).state,rep=False)
    if ref is None: ref=run(f"{n} ref7",lambda:P.solve(sp,te,p,y0=y,rtol=1e-7,integrator=I(max_steps=100000,persistent_newton=True)).state,rep=False)
    sim=run(f"{n} S simult 1e-7",lambda:P.solve_sensitivity(p,k,t_span=sp,t_eval=te,y0=y,settings=PS(rtol=1e-7,corrector="simultaneous",max_steps=100000))[2],rep=False)
    for rt in rts:
        kw={} if rt!=1e-4 else dict(atol=1e-3)
        d=run(f"{n} default {rt:g}",lambda:P.solve(sp,te,p,y0=y,rtol=rt,integrator=I(max_steps=100000),**kw).state,rep=False)
        a=run(f"{n} ff {rt:g}",lambda:P.solve(sp,te,p,y0=y,rtol=rt,forward_fast=True,integrator=I(max_steps=100000),**kw).state)
        s=run(f"{n} S {rt:g}",lambda:P.solve_sensitivity(p,k,t_span=sp,t_eval=te,y0=y,settings=PS(rtol=rt,max_steps=100000,**kw))[2])
        print(f"      relerr default {cmpr(d,ref):.1e}  ff {cmpr(a,ref):.1e}  S {cmpr(s,sim):.1e}",flush=True)
if __name__=="__main__":
    for n in sys.argv[2:]:
        for u in sys.argv[1].split(","):
            f,T=CASES[n]; P,y=f(u); go(f"{n}[{u}]",P,y,np.array([0.,.1,.35,.7,1.])*T*DAY[u],rts=(1e-4,1e-6,1e-8) if u=="d" else (1e-6,))
    save("mix_"+sys.argv[2])
