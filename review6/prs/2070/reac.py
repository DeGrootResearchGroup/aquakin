"""An absent food chain (X<->L lysis pair, predator Z) in every reactor and route. GOT max |X,L,Z|, RIGHT 0."""
import sys,warnings; warnings.simplefilter("ignore")
import numpy as np, jax, jax.numpy as jnp, aquakin, diffrax, optimistix as optx
from aquakin import *; from aquakin.plant import *; from orgm import *
print(aquakin.__file__)
CO=SpatialConditions.uniform(1,T=293.15); IC=IntegratorConfig
def st(rt=1e-6,**k): return SolverSettings(rtol=rt,integrator=IC(**k))
def show(l,f):
    try: r=f(); print(f"{l:58s} {r}",flush=True)
    except Exception as e: print(f"{l:58s} {type(e).__name__}: {str(e)[:170]}",flush=True)
for clock,f in (("d",1.),):
    m=org(clock,f); ix=np.array([m.species_index[s] for s in AB]); C0=m.default_concentrations(); T=2000.*f
    mx=lambda y:"%.2g"%np.abs(np.asarray(y)[...,ix]).max(); te=jnp.linspace(0,T,9)
    sd=C0.at[ix[0]].set(1e-9)
    print(clock,"seeded 1e-9 ->",np.asarray(BatchReactor(m,CO,settings=st()).solve(sd,(0.,T),te).C)[-1])
    for lab,k in (("default",{}),("o5",dict(order=5)),("pers",dict(persistent_newton=True)),("col",dict(colored_jacobian=True)),("fm10 dt",dict(factormax=10.)),("o5 fm10",dict(order=5,factormax=10.))):
        for rt in (1e-4,1e-6,1e-9): show(f"batch {clock} {lab} {rt:.0e}",lambda:mx(BatchReactor(m,CO,settings=st(rt,**k)).solve(C0,(0.,T),te).C))
    show(f"batch {clock} events o5",lambda:mx(BatchReactor(m,CO,settings=st(order=5)).solve(C0,(0.,T),te,events=[Event(at_times=[500.*f,900.*f],apply=lambda t,C,p:C.at[3].add(500.))]).C))
    if clock=="d":
        ve=jax.vmap(lambda c:BatchReactor(m,CO,settings=st(order=5)).solve(c,(0.,T),te,params=m.default_parameters()).C)
        b=jnp.stack([C0,C0.at[ix[0]].set(1e-9),C0*1.3]); show("batch vmap [absent, seeded, absent]",lambda:[mx(z) for z in ve(b)])
        show("batch user Kvaerno5(VeryChord LU)",lambda:mx(BatchReactor(m,CO,settings=st(solver=diffrax.Kvaerno5(root_finder=diffrax.VeryChord(rtol=1e-8,atol=1e-8)))).solve(C0,(0.,T),te).C))
        show("batch user solver=Kvaerno5()",lambda:mx(BatchReactor(m,CO,settings=st(solver=diffrax.Kvaerno5())).solve(C0,(0.,T),te).C))
        show("batch user solver=KenCarp4()",lambda:mx(BatchReactor(m,CO,settings=st(solver=diffrax.Kvaerno4())).solve(C0,(0.,T),te).C))
    g=AxialGeometry(length=100.,n_cells=12); v=.05/f*100
    for lab,k in (("default",{}),("o5",dict(order=5)),("col",dict(colored_jacobian=True)),("dense o5",dict(order=5,colored_jacobian=False)),("pers",dict(persistent_newton=True))):
        show(f"dispersed {clock} {lab}",lambda:mx(DispersedFlowReactor(m,CO,g,v,dispersion=50./f,settings=st(**k)).solve(C0,(0.,T),te,inlet=C0).C))
        for sol in (True,):
            show(f"biofilm {clock} {lab}",lambda:mx(BiofilmReactor(m,CO,n_layers=8,thickness=1e-3,area_per_volume=100.,diffusivity=1e-4/f,boundary_layer=1e-4,soluble_mask=jnp.array([0,0,0,1,1,0],bool),settings=st(**k)).solve(C0,(0.,T),te).profile))
    show(f"pfr {clock} o5",lambda:mx(PlugFlowReactor(m,CO,11,length=100.,velocity=100./T,settings=st(order=5)).solve(C0).C))
    show(f"track {clock} o5",lambda:mx(ParticleTrackReactor(m,Track(t=te,fields={"T":jnp.full(9,293.15)}),settings=st(order=5)).solve(C0).C))
    show(f"cfd {clock} o5 dt=300 x8",lambda:(lambda r:mx(__import__("functools").reduce(lambda c,_:r.step(c,{"T":jnp.full(2,293.15)},300.*f),range(8),jnp.stack([C0]*2))))(CFDReactor(m,settings=st(order=5))))
