import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp, dataclasses, time, sys, tempfile
from aquakin.plant import *
from aquakin.plant.performance import EvaluationSettings
from aquakin import PlantSolution
print(aquakin.__file__)
a1=aquakin.load_model("asm1"); a3=aquakin.load_model("asm3"); a2=aquakin.load_model("asm2d")
FEED={"asm1":dict(SS=100.,XS=80.,SNH=30.,XB_H=400.,XB_A=60.,SALK=9.),"asm3":dict(SS=100.,XS=80.,SNH4=30.,XH=400.,XA=60.,SALK=9.,XSS=474.),"asm2d":dict(SF=60.,SA=40.,XS=80.,SNH4=30.,XH=400.,XAUT=60.,SPO4=5.,SALK=9.,XTSS=474.)}
OX={"asm1":"SO","asm3":"SO2","asm2d":"SO2"}
def cs(T): return np.exp(-139.34411+1.575701e5/T-6.642308e7/T**2+1.2438e10/T**3-8.621949e11/T**4)
def show(tag,got,right,rt=1e-4):
    print(f"{'ok ' if abs(got-right)<=rt*max(abs(right),1e-9) else 'BAD'} {tag:46s} got {got:.8g} right {right:.8g}",flush=True)
def one(u,m,clock="d",Q=1000.,T=293.15,port="in",feed=None):
    p=Plant("p",time_unit=clock); p.add_unit(u); f=InfluentSeries.constant(m,Q=Q,T=T,**{**FEED.get(m.name,{}),**(feed or {})}); p.add_influent("f",f,to=f"{u.name}.{port}"); return p
def tz(f,t): return np.trapezoid(f,t)/(t[-1]-t[0])
def ok(tag,p,kla,sat,V,T1=1.,n=401,name="r",ox="SO",perday=1.,fac=1.,params=None,window=None,te=None):
    try:
        te=np.linspace(0,T1,n) if te is None else te
        sol=p.solve((0,T1),t_eval=jnp.asarray(te),**({} if params is None else dict(params=params))); ev=p.evaluate(sol,settings=EvaluationSettings(window=window))
        dense=np.linspace(*(window or (0,T1)),6001); ds=p.solve((0,T1),t_eval=jnp.asarray(dense),rtol=1e-8,**({} if params is None else dict(params=params)))
        so=np.asarray(ds.C_named(name,ox)); st=np.asarray(ds.unit_state(name)) ; v=V(st) if callable(V) else V
        k=kla(dense,ds) if callable(kla) else kla
        show(tag,ev.oxygen["by_tank"][name],tz(k*(sat-so)*v,dense)*perday*fac/1000,1e-3)
        return sol,ev
    except Exception as e: print("ERR",tag,type(e).__name__,str(e)[:300])
C={"T":293.15}
for m in (a1,a3,a2): ok(f"cstr {m.name}",one(CSTRUnit("r",m,500.,["in"],aeration=Aeration(kla=120.,species=OX[m.name]),conditions=C),m),120.,8.,500.,ox=OX[m.name])
T=283.15
ok("alpha beta pf T",one(CSTRUnit("r",a1,500.,["in"],aeration=Aeration(kla=150.,alpha=.6,beta=.95,pressure_factor=.9,temperature_correction=True,do_sat=9.),conditions=C),a1,T=T),150*.6*1.024**-10,9*.95*.9*cs(T)/cs(293.15),500.)
p=one(CSTRUnit("r",a1,500.,["in"],aeration=Aeration(kla=100.),conditions=C),a1); q=p.default_parameters().at[p.parameter_index("r.kla")].set(200.).at[p.parameter_index("r.alpha")].set(.5).at[p.parameter_index("r.beta")].set(.9); ok("other params",p,100.,7.2,500.,params=q)
ok("size parameter volume",one(CSTRUnit("r",a1,500.,["in"],aeration=Aeration(kla=100.),conditions=C),a1),100.,8.,500.,window=(.3,.7))
sig=lambda p,g=1.:(lambda d,ds:np.array([g*float(next(iter(p.signals_at(float(t),y).values()))) for t,y in zip(d[::20],ds.state[::20])]).repeat(1))
def okc(tag,p,g,V=500.,name="r",clock=1.,T1=1.,ox="SO"):
    te=np.linspace(0,T1,301); sol=p.solve((0,T1),t_eval=jnp.asarray(te)); ev=p.evaluate(sol); k=np.array([g*float(next(iter(p.signals_at(float(t),y).values()))) for t,y in zip(te,sol.state)]); show(tag,ev.oxygen["by_tank"][name],tz(k*(8-np.asarray(sol.C_named(name,ox)))*V,te)*clock/1000,1e-6)
p=one(CSTRUnit("r",a1,500.,["in"],aeration=Aeration(do_setpoint=2.,alpha=.5,gain=.7),conditions=C),a1); okc("DO control d",p,.35)
p=one(CSTRUnit("r",a1,500.,["in"],aeration=Aeration(do_setpoint=2.,alpha=.5),conditions=C),a1,"h"); okc("DO control h",p,.5,clock=24.,T1=24.)
p=one(CSTRUnit("r",a1,500.,["in"],aeration=Aeration(kla=5.),conditions=C),a1,"h"); ok("cstr hours",p,5.,8.,500.,T1=24.,perday=24.)
p=one(CSTRUnit("r",a1,500.,["in"],aeration=Aeration(kla=5/3600),conditions=C),a1,"s"); ok("cstr seconds",p,5/3600.,8.,500.,T1=86400.,perday=86400.)
p=one(CSTRUnit("r",a1,500.,["in"],aeration=Aeration(kla_signal="k"),conditions=C),a1); p.add_unit(ExpressionController("cc",signal_name="k",law="100+50*t")) ; ok("ramped kLa law",p,lambda d,s:100+50*d,8.,500.)
ok("MBR",one(MBRUnit("r",a1,1000.,aeration=Aeration(kla=120.),waste_flow=50.,conditions=C,input_port="in"),a1),120.,8.,1000.)
ok("IFAS",one(IFASUnit("r",a1,1000.,["in"],specific_surface_area=500.,fill_fraction=.4,biofilm_thickness=5e-4,aeration=Aeration(kla=120.),conditions=C),a1),120.,8.,1000.)
def sbr(settle=True): return SBRUnit("r",a1,[SBRPhase("fill",.05,feed=True),SBRPhase("a",.1,kla=240.),SBRPhase("anox",.05,mixed=True),SBRPhase("b",.05,kla=120.),SBRPhase("settle",.05,settle=True),SBRPhase("decant",.05,decant=True)],full_volume=1000.,feed_flow=4000.,decant_flow=4000.,settling=InterfaceSettling(v_settle=200.,area=200.),initial_fraction=.5,conditions=C,feed="storage",storage_volume=600.,input_port="in",aeration=SBRAeration(alpha=.7,beta=.9))
def ks(d,s):
    x=np.mod(d,.35); return .7*np.where((x>=.05)&(x<.15),240.,np.where((x>=.2)&(x<.25),120.,0.))
iV=a1.n_species
for n in (401,8,3): ok(f"SBR saved {n}x",one(sbr(),a1,Q=500.),ks,7.2,lambda st:st[:,iV],T1=1.05,n=n)
ok("SBR window mid",one(sbr(),a1,Q=500.),ks,7.2,lambda st:st[:,iV],T1=1.05,n=43,window=(.2,.9))
# plant with storage tank (no aeration) + two models
p=Plant("two",time_unit="d"); p.add_unit(CSTRUnit("x",a1,500.,["in"],aeration=Aeration(kla=120.),conditions=C)); p.add_unit(CSTRUnit("y",a3,300.,["in"],aeration=Aeration(kla=60.,species="SO2"),conditions=C)); p.add_unit(StorageTank("st",a1,volume=300.,output_flow=900.))
p.add_influent("f1",InfluentSeries.constant(a1,Q=1000.,**FEED["asm1"]),to="st.in"); p.connect("st.out","x"); p.add_influent("f2",InfluentSeries.constant(a3,Q=500.,**FEED["asm3"]),to="y.in")
s,ev=ok("two models x",p,120.,8.,500.,name="x"); ok("two models y",p,60.,8.,300.,name="y",ox="SO2"); show("sum",ev.oxygen["transferred"],sum(ev.oxygen["by_tank"].values()))
# steady
p=one(CSTRUnit("r",a1,500.,["in"],aeration=Aeration(kla=120.),conditions=C),a1); ss=p.steady_state(); s=PlantSolution(t=jnp.zeros(1),state=ss.state[None],plant=p,params=p.default_parameters()); show("steady",p.evaluate(s).oxygen["transferred"],120*(8-float(p.named_state(ss.state)["r"]["SO"]))*.5,1e-9)
# stripping
for tag,ae in (("strip surface model gases",Aeration(kla=10.,stripped={"SNH":.01})),("species=SNH stripped, no oxygen",Aeration(kla=10.,species="SNH",do_sat=0.))):
    p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit("r",a1,500.,["in"],aeration=Aeration(kla=120.),conditions=C)); p.add_unit(CSTRUnit("w",a1,500.,["in"],aeration=ae,conditions=C)); p.add_influent("f",InfluentSeries.constant(a1,Q=1000.,**FEED["asm1"]),to="r.in"); p.connect("r","w")
    ev=p.evaluate(p.solve((0,1.),t_eval=jnp.linspace(0,1,11))); print("  ",tag,ev.oxygen,[n for n in ev.notes if "oxygen" in n])
