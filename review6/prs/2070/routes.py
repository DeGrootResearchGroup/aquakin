"""Differentiation, calibration and design routes on a CSTR reactor/plant with the absent chain. GOT max |X,L,Z|, RIGHT 0."""
import sys,warnings; warnings.simplefilter("ignore")
import numpy as np, jax, jax.numpy as jnp, aquakin, diffrax
from aquakin import *; from aquakin.plant import *; from orgm import *
print(aquakin.__file__); m=org(); ix=np.array([m.species_index[s] for s in AB]); mx=lambda y:"%.2g"%np.abs(np.asarray(y)[...,ix]).max()
CO=SpatialConditions.uniform(1,T=293.15); IC=IntegratorConfig; T=2000.; te=jnp.linspace(0,T,9); C0=m.default_concentrations()
def show(l,f):
    try: r=f(); print(f"{l:50s} {r}",flush=True)
    except Exception as e: print(f"{l:50s} {type(e).__name__}: {str(e)[:170]}",flush=True)
p=m.default_parameters(); kmu=m.parameters.index("gx.mu") if hasattr(m,"parameters") and "gx.mu" in list(m.parameters) else None
print([n for n in dir(m) if "param" in n][:12])
names=list(m.param_index) ; kmu=names.index([n for n in names if n.endswith("mu")][0]); kw=names.index([n for n in names if n.endswith("kw")][0]); print(names[kmu],names[kw])
for order in (3,5):
    for md,me in (("reverse","stable"),("forward","through_solve"),("reverse","through_solve"),("forward","staggered")):
        def f(q,md=md,me=me): return BatchReactor(m,CO,settings=SolverSettings(rtol=1e-6,integrator=IC(order=order),diff=DifferentiationConfig(mode=md,method=me))).solve(C0,(0.,T),te,params=q).C
        def go():
            if md=="forward": y,d=jax.jvp(f,(p,),(jnp.zeros_like(p).at[kw].set(1.),)); return mx(y),"dX/dkw "+mx(d),"dS/dkw %.4g"%d[-1,3]
            (g,y)=jax.grad(lambda q:(lambda y:(y[-1,3],y))(f(q)),has_aux=True)(p); return mx(y),"dS/dkw %.5g dS/dmu %.3g"%(g[kw],g[kmu])
        show(f"batch order {order} {md}/{me}",go)
P=Plant("t",time_unit="d"); P.add_unit(CSTRUnit("tank",m,volume=1000.,input_port_names=["in"],conditions={"T":293.15}))
P.add_influent("feed",InfluentSeries.constant(m,{"S":300.,"N":60.,"W":5.},Q=50.),to="tank.in"); P.register_stream("effluent","tank.out"); y0=C0
wn=[n for n in P.parameter_names() if n.endswith("kw")][0] if callable(P.parameter_names) else [n for n in P.parameter_names if n.endswith("kw")][0]
print(wn)
for k,o in {"default":{}, "o5":dict(integrator=IC(order=5)),"col":dict(integrator=IC(colored_jacobian=True)),"ff":dict(forward_fast=True),"user Kv5":dict(integrator=IC(solver=diffrax.Kvaerno5())),"user Kv4":dict(integrator=IC(solver=diffrax.Kvaerno4(root_finder=diffrax.VeryChord(rtol=1e-8,atol=1e-8)))),"user ImplicitEuler":dict(integrator=IC(solver=diffrax.ImplicitEuler()))}.items():
    show(f"plant {k}",lambda:mx(P.solve((0.,T),y0=y0,t_eval=te,rtol=1e-6,**o).state))
for c in ("staggered","simultaneous"):
    def s():
        r=P.solve_sensitivity(P.default_parameters(),[wn],t_span=(0.,T),y0=y0,t_eval=te,settings=PlantSensitivitySettings(corrector=c)); return mx(r[1]), "S absent %.2g"%np.abs(np.asarray(r[2]))[:,ix].max()
    show(f"plant solve_sensitivity {c}",s)
def tr():
    r=P.adjoint_trajectory((0.,T),y0=y0); y=[v for v in vars(r).values() if getattr(v,'ndim',0)==2 and v.shape[1]==6]; return [mx(v) for v in y]
show("plant adjoint_trajectory",tr)
