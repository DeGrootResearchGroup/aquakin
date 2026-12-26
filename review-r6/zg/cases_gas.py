"""Loss and gradient at the start: fits whose data cannot respond, beside healthy ones."""
import warnings; warnings.simplefilter("ignore")
import sys; sys.path.insert(0,"/tmp/claude-0/s/454775769116/scratchpad/zg")
import zgplugin as Z, numpy as np, jax.numpy as jnp, aquakin
from aquakin.plant import *
A=aquakin.load_model("asm1"); t=jnp.array([.5,1.,2.])
def show(name,f):
    Z.LAST.clear()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: r=f(); res=f"start->{ {k:float(f'{v:.5g}') for k,v in r.params_named.items()} } conv={r.converged} it={r.n_iter} warns={len([x for x in w if 'x64' not in str(x.message)])}"
        except Exception as e: res=f"{type(e).__name__}: {str(e)[:120]}"
    print(f"{name:34s} v0={Z.LAST.get('v')} g={Z.LAST.get('g')} | {res}",flush=True)
r=aquakin.BatchReactor(A,A.default_conditions()); C0=A.default_concentrations(); s=r.solve(C0,t_span=(0.,2.),t_eval=t)
def rf(sp,free,data=None,**k):
    y=(np.asarray(s.C_named(sp)) if data is None else data)*1.05
    return lambda: aquakin.calibrate(r,C0,jnp.asarray(y),t,free,observed_species=[sp],laplace=False,**k)
m=aquakin.load_model("adm1"); d=Plant("adm",time_unit="d"); d.add_unit(ADM1DigesterUnit("digester",m,volume=3400.)); d.add_influent("feed",InfluentSeries.constant(m,Q=170.),to="digester.inlet")
ds=d.solve(t_span=(0.,2.),t_eval=t); y=np.asarray(ds.C_named("digester","S_gas_ch4"))[:,None]*1.05
for n in ("digester.effluent","digester"): show(f"digester gas from {n}",lambda: d.calibrate(jnp.asarray(y),t,["adm1.k_m_ac"],observables=[(n,["S_gas_ch4"])]))
