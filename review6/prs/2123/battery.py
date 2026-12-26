"""Default reverse gradient of a plant whose inputs change late, against the dense backward and central differences.
usage: battery.py case... ; every plant here has at least 50 states."""
import sys, warnings, time, aquakin, jax, numpy as np, jax.numpy as jnp
from aquakin import IntegratorConfig, Aeration, CSTRUnit
from aquakin.plant import (Plant, InfluentSeries, InfluentExpression, MixerUnit, SetpointSplitter, ExpressionController,
    RecordedSignal, SignalRecord, StorageTank, DosingUnit, Reagent, SBRUnit, SBRPhase)
import aquakin.plant as ap
a=aquakin.load_model("asm1")
F0=dict(SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,XB_A=1.,SNH=31.56,SND=6.95,XND=10.59,SALK=7.)
vec=lambda **k:np.array([{**F0,**k}.get(s,0.) for s in a.species])
def ser(t,Q=None,C=None,T=None,model=a):
    n=len(t); return InfluentSeries(t=np.array(t,float),Q=np.full(n,1000.) if Q is None else np.array(Q,float),C=np.array([vec()]*n) if C is None else np.array(C),model=model,T=T)
def line(feed,n=4,unit="d",kla="120",back="500",extra=None,Vs=300.,temp=False):
    s=1. if unit=="d" else 24.
    p=Plant("p",time_unit=unit); p.add_unit(MixerUnit("mix",["f","r"],a))
    for i in range(n):
        p.add_unit(CSTRUnit(f"t{i}",a,volume=Vs,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(kla_signal="kla")))
    if isinstance(kla,str): p.add_unit(ExpressionController("blow",signal_name="kla",law=kla))
    else: p.add_unit(RecordedSignal("log",signal_name="kla",record=kla))
    p.add_unit(SetpointSplitter("sp",a,{"r":back},remainder_port="out"))
    p.add_influent("f",feed,to="mix.f"); prev="mix"
    for i in range(n): p.connect(prev,f"t{i}"); prev=f"t{i}"
    p.connect(prev,"sp"); p.connect("sp.r","mix.r"); return p
def expr(Q,**c): return InfluentExpression(a,Q=Q,composition={**{k:v for k,v in F0.items()},**c})
hi=vec(SS=150.,SNH=50.,XS=350.); lo=vec()
C={}
C["pump_clip"]=lambda:(line(ser([0,60]),back="500 + 1500*clip(t-9,0,1)"),11.,"t3","SNH",1)
C["kla_ramp"]=lambda:(line(ser([0,60]),kla="120 - 90*clip((t-9)/0.5,0,1)"),11.,"t3","SNH",1)
C["several"]=lambda:(line(ser([0,6,7,60],Q=[1000,1000,1600,1600]),kla="120 - 60*clip(t-8,0,1)",back="500 + 900*clip(t-10,0,1)"),12.,"t3","SNO",1)
C["day_pulse"]=lambda:(line(expr("1000 + 800*step(t-7)*step(8-t)",SNH="31.6 + 20*step(t-7)*step(8-t)")),9.,"t3","SNH",1)
C["sine_pulse"]=lambda:(line(expr("1000 + 900*max(0, sin(pi*(t-7)))*step(t-7)*step(8-t)")),9.,"t3","SNH",1)
C["ramp3min"]=lambda:(line(ser([0,7,7+3/1440,60],Q=[1000,1000,2000,2000],C=[lo,lo,hi,hi])),8.,"t3","SNH",1)
C["rec15min"]=lambda:(line(ser(np.r_[np.arange(0,7.0001,1/96),7+1/96,60],Q=np.r_[np.full(673,1000.),1700,1700])),8.,"t3","SNH",1)
C["recorded_kla"]=lambda:(line(ser([0,60]),kla=SignalRecord([0,8,9,10,60],[120.,120.,40.,150.,150.])),10.5,"t3","SNH",1)
C["temp_ramp"]=lambda:(line(ser([0,7,9,60],T=np.array([293.15,293.15,283.15,283.15]))),11.,"t3","SNH",1)
C["hourly"]=lambda:(line(ser([0,200,224,2000],Q=np.array([1000,1000,2000,2000])/24.),unit="h",kla="5 - 3*clip((t-210)/12,0,1)",back="20 + 60*clip((t-220)/12,0,1)"),260.,"t3","SNH",1)
C["minutes"]=lambda:(line(ser([0,9000,9100,90000],Q=np.array([1000,1000,2000,2000])/1440.),unit="min",kla="120/1440",back="500/1440"),11000.,"t3","SNH",1)
def storage():
    p=line(ser([0,60])); p.add_unit(StorageTank("st",a,volume=500.,output_flow=200.,initial_fraction=.5))
    p.add_influent("rej",ser([0,8,9,60],Q=[200,200,350,350],C=[hi]*4),to="st.in"); return p,11.,"st","SNH",1
C["storage"]=storage
def store_line():
    p=Plant("p",time_unit="d"); p.add_unit(StorageTank("st",a,volume=1500.,level_setpoint=700.,level_gain=3.,output_flow_bias=1000.,initial_fraction=.5))
    p.add_influent("f",ser([0,8,9,60],Q=[1000,1000,1500,1500],C=[lo,lo,hi,hi]),to="st.in"); 
    for i in range(4): p.add_unit(CSTRUnit(f"t{i}",a,volume=300.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(kla=120.)))
    outs=p.units["st"].output_ports; print(outs); p.add_unit(MixerUnit("m",list(outs),a))
    for o in outs: p.connect("st."+o,"m."+o)
    p.connect("m","t0"); [p.connect(f"t{i}",f"t{i+1}") for i in range(3)]; return p,11.,"t3","SNH",1
C["storage_line"]=store_line
def dose():
    p=Plant("p",time_unit="d"); pass
    p.add_unit(DosingUnit("d",Reagent.from_species(a,SS=4e5),setpoint=3.0,measured_species="SNO",sensor="t3",flow_max=3.,Kp=-.1,Ti=.5) if 0 else DosingUnit("d",Reagent.from_species(a,SS=4e5),setpoint=8.0,measured_species="SNO",sensor="t1",flow_max=5.,flow_offset=.2,Kp=.02,Ti=1.))
    p.add_influent("f",ser([0,8,9,60],Q=[1000,1000,1500,1500],C=[lo,lo,vec(SNH=45.),vec(SNH=45.)]),to="d.in")
    for i in range(4): p.add_unit(CSTRUnit(f"t{i}",a,volume=400.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(kla=150. if i!=1 else 5.)))
    p.connect("d","t0"); [p.connect(f"t{i}",f"t{i+1}") for i in range(3)]; return p,11.,"t3","SNO",1
C["dosing_loop"]=dose
def sbr():
    from aquakin.plant import InterfaceSettling
    p=Plant("p",time_unit="d")
    ph=[SBRPhase("fill",.1,feed=True),SBRPhase("react",.25,kla=150.),SBRPhase("settle",.05,settle=True),SBRPhase("decant",.1,decant=True)]
    for i in range(3): p.add_unit(CSTRUnit(f"t{i}",a,volume=200.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(kla=120.)))
    p.add_unit(SBRUnit("sbr",a,ph,full_volume=1000.,feed_flow=2500.,decant_flow=2500.,settling=InterfaceSettling(v_settle=400.,area=200.),conditions={"T":293.15},feed="storage",storage_volume=1500.))
    p.add_influent("f",ser([0,8,9,60],Q=[400,400,480,480],C=[lo,lo,hi,hi]),to="t0.in")
    p.connect("t0","t1"); p.connect("t1","t2"); p.connect("t2","sbr.feed"); return p,10.3,"sbr","SNH",1
C["sbr"]=sbr
def bsm2():
    from aquakin.plant.bsm import bsm2_asm1_model,bsm2_constant_influent,bsm2_parameters,bsm2_warm_start,build_bsm2
    m=bsm2_asm1_model(); d=aquakin.load_model("adm1"); p=build_bsm2(m,d); b=bsm2_constant_influent(m)
    q=np.asarray(b.Q)[0]; c=np.asarray(b.C)[0]; c2=c.copy(); c2[m.species_index["SNH"]]*=1.5
    p.add_influent("feed",InfluentSeries(t=np.array([0,12,12.5,60.]),Q=q*np.array([1,1,1.4,1.4]),C=np.array([c,c,c2,c2]),model=m,T=None))
    return p,14.,"tank5","SNH",dict(y0=jnp.asarray(bsm2_warm_start(p)),params=bsm2_parameters(m,d))
C["bsm2"]=bsm2
def bsm1(tak=True):
    from aquakin.plant.bsm import build_bsm1,bsm1_warm_start
    from aquakin.plant.influent import load_bsm1_influent
    p=build_bsm1(a,use_takacs=tak); b=load_bsm1_influent("dry",a); q=float(b.Q.mean()); c=np.asarray(b.C.mean(axis=0)); c2=c.copy(); c2[a.species_index["SNH"]]*=1.4
    p.add_influent("feed",InfluentSeries(t=np.array([0,12,12.3,60.]),Q=q*np.array([1,1,1.4,1.4]),C=np.array([c,c,c2,c2]),model=a)); return p,13.,"tank5","SNH",dict(y0=bsm1_warm_start(p,a))
C["bsm1"]=bsm1; C["bsm1ideal"]=lambda:bsm1(False)
if __name__=="__main__":
    print(aquakin.__file__)
    for case in sys.argv[1:] or [k for k in C if k!="bsm2"]:
        try:
            p,T,u,s,o=C[case](); o=o if isinstance(o,dict) else {}; y0=o.get("y0"); kw={} if y0 is None else dict(y0=y0)
            v0=o.get("params"); v0=p.default_parameters() if v0 is None else jnp.asarray(v0); p.initial_state(); mm=p.units[u].model
            j=p._state_layout[u][0]+mm.species_index[s]; names=p.parameter_names()
            def f(v,rtol=1e-7,**k): return p.solve(t_span=(0,T),t_eval=jnp.asarray([T]),params=v,rtol=rtol,**kw,**k).state[-1,j]
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always"); t=time.time(); g=np.asarray(jax.grad(f)(v0)); tg=time.time()-t
            t=time.time(); d=np.asarray(jax.grad(lambda v:f(v,integrator=IntegratorConfig(colored_jacobian=False)))(v0)); td=time.time()-t
            y=float(f(v0)); eg,ed=g*np.asarray(v0)/y,d*np.asarray(v0)/y; r=np.abs(eg-ed)/np.abs(ed).max(); k=int(np.nanargmax(r)); top=np.argsort(-np.abs(ed))[:2]
            fd=[]
            for i in top:
                h=1e-3; fd.append(float((f(v0.at[i].multiply(1+h),1e-9)-f(v0.at[i].multiply(1-h),1e-9))/2/h/y))
            b=p._colored._adjoint_builder; rf=b[4]; nc=b[1]
            print(f"{case:13s} n={b[3]} colours {nc} ok={b[2]} coloured={p.colored_jacobian_decision()} | elast GOT {np.round(eg[top],6)} dense {np.round(ed[top],6)} fd {np.round(fd,6)} {[names[i] for i in top]} | worst diff/max {r[k]:.2e} ({names[k]}) nan={np.isnan(g).any()} | {tg:.0f}s vs dense {td:.0f}s warn {[str(x.message)[:80] for x in w]}",flush=True)
        except Exception as e: print(case,type(e).__name__,str(e)[:400].replace(chr(10)," "),flush=True)
