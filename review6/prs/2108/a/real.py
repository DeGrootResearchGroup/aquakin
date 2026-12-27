"""Does the thickener loop, output its inert SI, warn for real with a right pattern? AD's weight 1, my 1e-4, and the system term."""
import vjp,sys; import fa; from fa import *
from aquakin.utils.run_warnings import collect_warnings
fa.P.PatternedJacobian.checked,fa.P.step_miss=fa.ORIG
for lab,k in(('|kappa_j|/dt',dict(ad=1.)),('1e-4 of it',dict(ad=1e-4)),('system term 1e-5',dict(sysw=1e-5))):
    vjp.patch(**k); p,y0,_=make('thickener'); q=p.default_parameters(); y=p.initial_state()
    with collect_warnings() as w: g=np.asarray(jax.grad(lambda z:p.solve((0.,.5),jnp.array([.5]),params=z,y0=y,rtol=1e-6,atol=1e-8,integrator=IntegratorConfig(colored_jacobian=True)).state[-1,0])(q)); jax.effects_barrier()
    print(TREE,lab,'warnings',[e['message'][:200] for e in w if 'sparsity pattern' in e['message']],flush=True)
