"""Absent organisms in one tank of other models, every solver option. GOT max|absent state|, RIGHT 0. 'seed' shows the tank supports them."""
import sys, time, warnings; warnings.simplefilter("ignore")
import jax, jax.numpy as jnp, numpy as np, aquakin
from aquakin import *
from aquakin.plant import *
print(aquakin.__file__)
base2d={"SF":60,"SA":40,"SI":30,"XI":25,"XS":125,"SALK":.007,"SHCO":.007}
C={ # model: (O2 name, feed, groups, kla, V)
"asm2d":("SO2",dict(SF=60,SA=40,SNH4=20,SPO4=6,SI=30,XI=25,XS=125,XH=30,SALK=.007,XTSS=180),[["XPAO","XPP","XPHA"],["XAUT"],["XPAO","XPP","XPHA","XAUT"]],60,4000),
"asm2d_tud":("SO",dict(SF=60,SA=40,SNH=20,SPO=6,SI=30,XI=25,XS=125,XH=30,SHCO=.007,XTSS=180),[["XPAO","XPP","XPHA","XGLY"],["XA"]],60,4000),
"asm3":("SO2",dict(SS=60,SNH4=30,SI=30,XI=25,XS=100,XH=30,SALK=.007,XSS=120),[["XA"],["XH","XSTO"]],60,8000),
"asm3_2step":("SO2",dict(SS=60,SNH4=30,SI=30,XI=25,XS=100,XH=30,SALK=.007,XSS=120),[["XAOB"],["XNOB"],["XAOB","XNOB"]],60,8000),
"asm3_2step_anammox":("SO2",dict(SS=5,SNH4=500,SNO2=600,SI=30,XI=25,XS=5,XH=3,SALK=.05,XSS=20),[["XAMX"]],0,40000),
"asm3_2step_comammox":("SO2",dict(SS=60,SNH4=30,SI=30,XI=25,XS=100,XH=30,SALK=.007,XSS=120),[["XCMX"],["XAOB","XNOB","XCMX"]],60,8000),
"asm3_biop":("SO",dict(SS=100,SNH4=30,SPO4=6,SI=30,XI=25,XS=100,XH=30,SHCO=.007,XTSS=120),[["XA"],["XPAO","XPP","XPHA"]],60,8000),
"asmn_n2o":("SO",dict(SI=30,SS=60,XI=25,XS=200,XB_H=5,SNH=30,SALK=7),[["XB_AOB"],["XB_NOB"],["XB_AOB","XB_NOB"]],60,8000)}
def tank(n,unit="d"):
    m=load_model(n); o,feed,groups,kla,V=C[n]; s={"d":1.,"s":86400.,"h":24.}[unit]
    P=Plant("t",time_unit=unit)
    kw={"aeration":Aeration(kla=kla/s,do_sat=8.,species=o)} if kla else {}
    P.add_unit(CSTRUnit("tank",m,volume=V,input_port_names=["in"],conditions={"T":293.15} if n!="asmn_n2o" else {"T":293.15,"pH":7.2},**kw))
    P.add_influent("feed",InfluentSeries.constant(m,{k:float(v) for k,v in feed.items()},Q=1000./s),to="tank.in"); return P,m,groups,s
OPT={"default":{}, "o5":dict(integrator=IntegratorConfig(order=5)),"col":dict(integrator=IntegratorConfig(colored_jacobian=True)),"pers":dict(integrator=IntegratorConfig(persistent_newton=True)),"ff":dict(forward_fast=True)}
if __name__=="__main__":
    for n in sys.argv[1].split(","):
        P,m,groups,s=tank(n); te=jnp.array([0.,30.,300.,1000.])
        for g in groups:
            ix=jnp.array([m.species_index[x] for x in g]); y0=P.initial_state().at[ix].set(0.)
            f0=P  # seed
            sd=np.asarray(P.solve((0.,1000.),y0=y0.at[ix[0]].set(1e-6),t_eval=te,rtol=1e-6).state)[-1,ix]
            r=[]
            for k,o in OPT.items():
                for rt in ((1e-4,1e-6,1e-9) if k in("default","o5","ff") else (1e-6,)):
                    try: y=np.asarray(P.solve((0.,1000.),y0=y0,t_eval=te,rtol=rt,**o).state); r.append(f"{k}/{rt:.0e}:{np.abs(y[:,ix]).max():.2g}{'' if y.min()>-1e-2 else ' MIN%.1e'%y.min()}")
                    except Exception as e: r.append(f"{k}/{rt:.0e}:{type(e).__name__} {str(e)[:60]}")
            for nm,f in (("rtss",lambda:P.run_to_steady_state(y0=y0)),("ss",lambda:P.steady_state(y0=y0,fallback=False)),("ssc",lambda:P.steady_state(y0=y0,fallback=False,colored_jacobian=True))):
                try: q=f(); r.append(f"{nm}:{np.abs(np.asarray(q.state)[ix]).max():.2g}/{bool(q.converged)}")
                except Exception as e: r.append(f"{nm}:{type(e).__name__} {str(e)[:60]}")
            print(n,"+".join(g),"seeded->",np.round(sd,2),"|"," ".join(r),flush=True)
