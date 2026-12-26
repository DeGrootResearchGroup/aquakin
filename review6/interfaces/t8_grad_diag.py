import sys, aquakin, jax, numpy as np, jax.numpy as jnp
import t5_digester_loop_grad as m
from aquakin import IntegratorConfig, DifferentiationConfig
case=sys.argv[1]; T=float(sys.argv[2]) if len(sys.argv)>2 else 8.
if case=="const": m.F0.update(m.F1)
if case=="nozero": m.F0.update(XND=.5,SND=.5,SNO=.1,SO=.1,XP=1.); m.F1.update(SNO=.1,SO=.1,XP=1.)
p=m.build(); v0=p.default_parameters(); ix=p._plant_param_index()
kw=dict(rtol=1e-8)
def f(v,**k):
    z=p.solve(t_span=(0,T),t_eval=jnp.asarray([T]),params=v,**{**kw,**k}); return 1000*p._split_state(z.state[-1])["dig"][m.d.species_index["S_IN"]]
print(case,"f",float(f(v0)))
ks=("asm1.muH","asm1.kh")
g=jax.grad(f)(v0); print("rev auto",[float(g[ix[k]]) for k in ks],flush=True)
if case!="const":
    g=jax.grad(lambda v:f(v,integrator=IntegratorConfig(colored_jacobian=False)))(v0); print("rev dense",[float(g[ix[k]]) for k in ks],flush=True)
for h in(1e-2,1e-3,1e-4):
    print("fd",h,[(float(f(v0.at[ix[k]].multiply(1+h)))-float(f(v0.at[ix[k]].multiply(1-h))))/2/h/float(v0[ix[k]]) for k in ks],flush=True)
