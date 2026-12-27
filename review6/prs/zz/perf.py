"""Builders bit for bit; time of a repeated solve; undershoot of ordinary solves fed to a second plant; limit search time."""
src=open("ok1.py").read(); exec(src[:src.index("for lab,ae in")])
import hashlib
from aquakin.plant.a2o import build_a2o; from aquakin.plant.bsm.bsm1 import build_bsm1,build_bsm1_closed_loop; from aquakin.plant.bsm.bsm2 import build_bsm2
h=lambda y:hashlib.sha256(np.asarray(y).tobytes()).hexdigest()[:12]
f=dict(SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,SNH=31.56,SND=6.95,XND=10.59,SALK=7.)
def p(lab,mk,T,feedback=None,**o):
    def g():
        P=mk(); t0=time.time(); s=P.solve((0.,T),t_eval=jnp.linspace(0,T,13),**o); np.asarray(s.state); t1=time.time(); tm=[]
        for _ in range(5): t2=time.time(); np.asarray(P.solve((0.,T),t_eval=jnp.linspace(0,T,13),**o).state); tm.append(time.time()-t2)
        q=P.default_parameters(); t3=time.time(); np.asarray(P.solve((0.,T),t_eval=jnp.linspace(0,T,13),params=q*1.0,**o).state); t4=time.time()
        # each unit's outlet as the feed of another plant
        worst=0.;bad=[]
        for u,un in P.units.items():
            for port in un.output_ports:
                try: st=P.stream(s,f"{u}.{port}"); C=np.asarray(st.C)
                except Exception: continue
                r=(-C.min(0)/np.maximum(np.abs(C).max(0),1.)).max(); worst=max(worst,r)
                try: InfluentSeries(t=s.t,Q=jnp.maximum(st.Q,0),C=jnp.asarray(C),model=st.model)
                except ValueError as e: bad.append(f"{u}.{port}: {str(e)[21:110]}")
        return f"{h(s.state)} first {t1-t0:.1f}s again {np.median(tm)*1e3:.0f} ms with params {1e3*(t4-t3):.0f} ms; worst undershoot {worst:.1e}; streams refused as a feed {len(bad)} {bad[:2]}"
    t(lab,g)
def b1(Q=18446.,**k):
    P=build_bsm1(a,**k); P.add_influent("feed",Q if not isinstance(Q,(float,str)) else (a.influent(f,Q=Q) if isinstance(Q,float) else InfluentExpression(a,Q=Q,composition=f,time_unit="d")),to="inlet_mix.fresh"); return P
t=lambda lab,fn:print(f"{lab:40s}",*( [fn()] if True else []),flush=True)
def safe(l,fn):
    try: print(f"{l:40s}",fn(),flush=True)
    except Exception as e: print(f"{l:40s}",type(e).__name__,str(e)[:200],flush=True)
t=safe
p("tank asm1",lambda:tank(Aeration(kla=100.)),.2); p("tank asm1, pattern feed",lambda:tank(Aeration(kla=100.),feed=InfluentExpression(a,Q="1000+300*sin(2*pi*t)",composition=FEED,time_unit="d")),.2)
from aquakin.plant.bsm import load_bsm1_influent
p("bsm1",b1,5.); p("bsm1 rtol 1e-4",b1,5.,rtol=1e-4); p("bsm1 rtol 1e-3",b1,5.,rtol=1e-3); p("bsm1 pattern",lambda:b1("18446+4000*sin(2*pi*t)"),5.)
p("bsm1 storm file",lambda:b1(load_bsm1_influent("storm",model=a) if "model" in load_bsm1_influent.__code__.co_varnames else load_bsm1_influent("storm")),5.); 
m2=load_model("asm2d")
def a2(): P=build_a2o(use_takacs=False); P.add_influent("feed",InfluentSeries.constant(m2,dict(SF=60.,SA=60.,SNH4=30.,SPO4=8.,SI=30.,XI=40.,XS=160.,XH=30.,SALK=.007,XTSS=180.),Q=18446.),to="front_mix.fresh"); return P
p("a2o",a2,3.); p("a2o rtol 1e-4",a2,3.,rtol=1e-4)
p("tank, seconds clock",lambda:tank(Aeration(kla=.001),feed=a.influent(FEED,Q=.0116),unit="s"),2000.)
P=b1(); 
t("edit a setting, then solve",lambda:[P.solve((0.,.1)),setattr(P.units["tank5"],"volume",1400.),time.time(),P.initial_state(),time.time()][-3:] and "ok")
try:
    from aquakin.plant.flow_setpoint import setting_limits
    for n in P.parameter_names():
        if n.split(".")[0] in P.units:
            v=float(P.default_parameters()[P.parameter_index(n)]); t0=time.time(); print(TREE,"limits",n,v,setting_limits(P,n,v),f"{1e3*(time.time()-t0):.0f} ms",flush=True)
except ImportError: pass
