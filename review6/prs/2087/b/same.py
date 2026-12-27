"""Plants without repeating expressions, to the last bit; shipped projects' studies; SBR with a cyclic feed."""
from c import *
import hashlib,shutil
from aquakin.plant.a2o import build_a2o; from aquakin.plant.bsm.bsm1 import build_bsm1,build_bsm1_closed_loop
h=lambda y:hashlib.sha256(np.asarray(y).tobytes()).hexdigest()[:16]
f=dict(SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,SNH=31.56,SND=6.95,XND=10.59,SALK=7.); a=load_model("asm1")
def p(lab,P,T,**o):
    t=time.time(); STEPS.clear()
    try: y=P.solve((0.,T),t_eval=jnp.linspace(0,T,9),**o).state; jax.effects_barrier(); print(TREE,lab,list(o),h(y),float(np.asarray(y)[-1].sum()),STEPS[-1:],f"{time.time()-t:.0f}s",flush=True)
    except Exception as e: print(TREE,lab,type(e).__name__,str(e)[:200],flush=True)
P=build_bsm1(a); P.add_influent("feed",InfluentExpression(a,Q="18446+4000*sin(2*pi*t)+3000*(step(t-2)-step(t-2.1))",composition=f,time_unit="d"),to="inlet_mix.fresh"); p("bsm1 sine and one pulse",P,7.); p("bsm1",P,7.,forward_fast=True); p("bsm1",P,7.,integrator=IC(order=5))
P=build_bsm1_closed_loop(a); P.add_influent("feed",a.influent(f,Q=18446.),to="inlet_mix.fresh"); p("bsm1 closed loop",P,5.)
P=build_a2o(use_takacs=False); m2=load_model("asm2d"); P.add_influent("feed",InfluentSeries.constant(m2,dict(SF=60.,SA=60.,SNH4=30.,SPO4=8.,SI=30.,XI=40.,XS=160.,XH=30.,SALK=.007,XTSS=180.),Q=18446.),to="front_mix.fresh"); p("a2o",P,5.)
ph=[SBRPhase("fill",.1,feed=True),SBRPhase("react",.3,kla=240.),SBRPhase("settle",.1,settle=True),SBRPhase("decant",.1,decant=True),SBRPhase("idle",.05)]
P=Plant("sbr",time_unit="d"); P.add_unit(SBRUnit("sbr",a,ph,full_volume=1000.,feed_flow=5000.,decant_flow=5000.,settling=InterfaceSettling(v_settle=400.,area=200.),initial_fraction=.5,conditions={"T":293.15},feed="batch"))
P.add_influent("feed",InfluentExpression(a,Q="5000*(1 - step(mod(t, 0.65) - 0.1))",composition=dict(SS=200.,SNH=40.,XS=150.,XB_H=50.),time_unit="d"),to="sbr.feed")
t=time.time()
for rt in (1e-6,1e-8):
    try: s=P.solve((0.,13.),t_eval=jnp.array([0.,6.5,13.]),rtol=rt); y=np.asarray(s.state); V=[float(x) for x in y[:,-1]]; print(TREE,"sbr batch feed rtol",rt,"last state per time",V,"SNH-ish",np.round(y[-1,:14],4).tolist(),f"{time.time()-t:.0f}s",flush=True)
    except Exception as e: print(TREE,"sbr",type(e).__name__,str(e)[:200])
from aquakin.study import run_study
Rt=os.path.dirname(os.path.dirname(aquakin.__file__)); d=tempfile.mkdtemp(dir="."); shutil.copytree(Rt+"/tests/fixtures/studies_0_6_0",d+"/p"); out=hashlib.sha256()
for n in ("evaluate","scenarios","rank","simulate_dynamic","calibrate","design"):
    q=f"{d}/p/studies/{n}"; shutil.rmtree(q+"/results",ignore_errors=True)
    try:
        run_study(q+"/study.yaml",replace=True); H=hashlib.sha256()
        for r,ds,fs in sorted(os.walk(q+"/results")):
            for x in sorted(fs): H.update(open(os.path.join(r,x),"rb").read())
        print(TREE,"study",n,H.hexdigest()[:16],flush=True)
    except Exception as e: print(TREE,"study",n,type(e).__name__,str(e)[:150])
shutil.rmtree(d)
