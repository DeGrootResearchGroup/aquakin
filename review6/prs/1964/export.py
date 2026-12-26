import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp, pickle, copy, hashlib, sys
from aquakin.plant import *
print(aquakin.__file__); a1=aquakin.load_model("asm1"); C={"T":293.15}
def h(s): return hashlib.md5(s.encode()).hexdigest()[:10]
def tr(n,f):
    try: print(n,f(),flush=True)
    except Exception as e: print(n,"ERR",type(e).__name__,str(e)[:200],flush=True)
def build(clock):
    k={"d":1.,"h":24.,"s":86400.,None:1.}[clock]; p=Plant("p",time_unit=clock) if clock else Plant("p")
    p.add_unit(CSTRUnit("t",a1,1000.,["in","ras"],aeration=Aeration(do_setpoint=2.),conditions=C)); p.add_unit(IdealClarifier("c",a1,underflow_Q=1000./k)); p.add_unit(SetpointSplitter("s",a1,{"waste":40./k},remainder_port="ras"))
    p.add_influent("f",InfluentSeries.constant(a1,Q=1000.,SS=60.,XS=100.,XI=50.,SNH=25.,SALK=7.,XB_H=20.),to="t.in"); p.connect("t","c"); p.connect("c.underflow","s"); p.connect("s.ras","t.ras"); p.register_stream("effluent","c.overflow"); p.register_stream("wastage","s.waste"); return p,k
for clock in ("d","h","s",None):
    p,k=build(clock)
    for nm,q in (("live",p),)+((("comp",p.compile()),) if hasattr(p,"compile") else ()):
        T=1.*k; sol=q.solve((0,T),t_eval=jnp.linspace(0,T,5)); s=sol.stream("effluent")
        print("==",clock,nm)
        tr("cols",lambda:list(s.to_dataframe(units_in_columns=True).columns)[:4]); tr("csv",lambda:h(s.to_csv())); tr("sol csv",lambda:h(sol.to_csv("t.csv") or open("t.csv").read()) if 0 else [h(sol.unit("t").to_csv())] if hasattr(sol,"unit") else "-")
        tr("Q_units",lambda:[getattr(s,a,None) for a in ("Q_units","Q_unit","time_unit","units") if hasattr(s,a)])
        tr("requested h",lambda:[np.asarray(z.t)[-1] for z in [q.solve((0,24.),t_eval=jnp.linspace(0,24.,5),time_unit="h")]])
        tr("plant.stream cols",lambda:list(q.stream(sol,"c.underflow").to_dataframe(units_in_columns=True).columns)[:3])
        tr("eval",lambda:h(repr(q.evaluate(sol)))); tr("mb",lambda:h(repr(q.mass_balance(sol)))); tr("spec",lambda:h(repr(q.to_spec()))); tr("sol.plant",lambda:h(repr(sol.plant.to_spec())))
        tr("pickle sol",lambda:len(pickle.dumps(sol))>0); tr("deepcopy sol",lambda:float(copy.deepcopy(sol).state[-1,0])); tr("names",lambda:h(repr(q.parameter_names())+repr(q.state_names())+repr(q.list_units())+repr(q.list_streams())))
        tr("steady",lambda:h(repr(np.asarray(q.steady_state().state).tolist())))
        tr("sens",lambda:h(repr(np.asarray(q.steady_state_sensitivity(q.default_parameters(),output_fn=lambda y:y[1],wrt=["s.waste","asm1.muH"])).round(9).tolist())))
        tr("check",lambda:h(q.check().summary())); tr("repr",lambda:repr(q)[:80] if nm=="live" else "-")
        # edit after solve, names changed
        if nm=="live":
            def ed():
                q.units["t"].volume=1500.; q.connect; x=q.solve((0,T),t_eval=jnp.array([0.,T])); q.register_stream("x","t.out"); return h(repr(np.asarray(x.state).tolist())),h(sol.stream("effluent").to_csv())
            tr("edit",ed)
for n in ("PlantSolution","default_atol","Connection","Plant","StreamSeries","AerationUnit","producer_inputs","did_you_mean","PlantCheck","SteadyResult"):
    print("import",n,hasattr(aquakin.plant.plant,n) or getattr(__import__("aquakin.plant.plant",fromlist=[n]),n,None) is not None)
