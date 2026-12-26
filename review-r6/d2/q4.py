import aquakin,jax.numpy as jnp,numpy as np,time,shutil
from aquakin.plant.bsm import *
from aquakin.plant import *
def T(f):
    t=time.time();print('==',f.__name__)
    try: f()
    except Exception as e: print('  !!',type(e).__name__,str(e)[:500])
    print('   %.0fs'%(time.time()-t),flush=True)
model=aquakin.load_model('asm1')
def mk(**k):
    b=build_bsm1(model,**k)
    b.add_influent("feed", model.influent({"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,"SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}, Q=18446.0)); return b
b=mk()
def norm():
    s=b.run_to_steady_state(criterion='norm'); e=b.stream(s.solution,b.effluent_endpoint); print(s.converged,s.time,float(e.C_named('SNH')[-1]))
def mb():
    s=b.solve((1.,3.),t_eval=jnp.linspace(1,3,201),y0=bsm1_warm_start(b)); m=b.mass_balance(s); print({k:float(m[k].relative_imbalance) for k in 'COD N'.split()})
    s=b.solve((0.,3.),t_eval=jnp.linspace(0,3,301),y0=bsm1_warm_start(b));
    s2=aquakin.PlantSolution(t=s.t[100:],state=s.state[100:],plant=b,params=b.default_parameters()); m=b.mass_balance(s2); print('days1-3 from warm',{k:float(m[k].relative_imbalance) for k in 'COD N'.split()})
def godunov():
    r=[]
    for f in('godunov','takacs'):
        p=mk(settler_interface_flux=f); s=p.steady_state(y0=bsm1_warm_start(p)); so=aquakin.PlantSolution(t=jnp.zeros(1),state=s.state[None],plant=p,params=p.default_parameters()); e=p.stream(so,'effluent'); r.append(np.asarray(e.C[0]))
        print(f,s.converged,s.method)
    print(np.max(np.abs(r[0]-r[1])/(r[1]+1e-9)))
def save():
    shutil.rmtree('runs',ignore_errors=True)
    week=b.solve((0.0,7.0),t_eval=[i/96 for i in range(673)])
    week.save("runs/week",streams=["effluent"],observables=[PlantObservable("effluent",("TN","COD"))])
    sv=aquakin.load_results("runs/week"); print(sv.tables)
    print(str(sv.read("measured",columns="effluent.TN",t=(6,7)))[:300]); print(str(sv.read("streams",columns="effluent.S*",stats=True))[:700])
    from aquakin.core.charts import draw,to_svg
    print(stream_chart(week,["influent","effluent"],"SNH").description); print(comparison_chart({"base":week,"saved":sv},"effluent","TN").description)
    ff=b.solve((0.,1.),forward_fast=True,integrator=aquakin.IntegratorConfig(dtmax=.1))
def doses():
    from aquakin.plant import FerricDose
    m=aquakin.load_model('asm2d'); a=build_a2o(m,ferric=FerricDose(flow=1.)); print(a.list_streams()); print(a.units['ferric'] if 'ferric' in a.units else [u for u in a.units])
    print(b.colored_jacobian_decision())
for f in(norm,mb,godunov,save,doses): T(f)
