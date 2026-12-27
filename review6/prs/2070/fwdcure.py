"""d SNH / d bH of the #2070 tank, order 5, rtol 1e-6, forward through the solve. CURE=1: optimistix's tangent solve given ExactZeros."""
import os,sys; sys.argv=['x']
import numpy as np, jax, jax.numpy as jnp, aquakin, optimistix as optx
from aquakin import *; from aquakin.plant import *
if os.environ.get('CURE'):
    from aquakin.integrate.exact_zeros import ExactZeros
    from optimistix import _adjoint as M
    orig=M.implicit_jvp
    M.implicit_jvp=lambda f,r,i,t,ls: orig(f,r,i,t,ExactZeros())
a=load_model("asm1"); P=Plant("tank",time_unit="d"); P.add_unit(CSTRUnit("tank",a,volume=4000.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(kla=100.,do_sat=8.)))
F=dict(SI=30.,SS=60.,XS=200.,SNH=30.,XB_H=5.,SALK=7.); P.add_influent("feed",InfluentSeries.constant(a,F,Q=1000.),to="tank.in"); A=a.species_index["XB_A"]; N=a.species_index["SNH"]; y0=P.initial_state().at[A].set(0.); p=P.default_parameters()
te=jnp.array([0.,30.,100.,300.,1000.,3000.]); k=P.parameter_index("asm1.bH")
s=lambda q,**o:P.solve((0.,3000.),y0=y0,t_eval=te,params=q,**o).state
h=1e-3*float(p[k])
if not os.environ.get('CURE'): print('RIGHT',(np.asarray(s(p.at[k].add(h),rtol=1e-9))-np.asarray(s(p.at[k].add(-h),rtol=1e-9)))[:,[N,A]]/2/h)
v=jnp.zeros_like(p).at[k].set(1.)
_,d=jax.jvp(lambda q:s(q,rtol=1e-6,integrator=IntegratorConfig(order=5),diff=DifferentiationConfig(mode="forward",method="through_solve")),(p,),(v,))
print('cure' if os.environ.get('CURE') else 'as is','dSNH,dXB_A',np.asarray(d[:,jnp.array([N,A])]))
g=jax.grad(lambda q:s(q,rtol=1e-6,integrator=IntegratorConfig(order=5),diff=DifferentiationConfig(method="through_solve"))[4,N])(p); print('reverse through dSNH/dbH 1000 d',float(g[k]))
