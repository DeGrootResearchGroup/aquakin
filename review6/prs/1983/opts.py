"""SBR, options, late start, dtmax, factormax, wrt_initial, operating, settings by name; sensitivity against FD."""
from common import *
from mix import fbrecycle,precip,go,cmpr
from aquakin.plant import Plant
sm=aquakin.load_model_from_file('/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/sbr_decay_model.yaml')
import pytest
from tests import conftest as CF
make=CF.make_small_sbr_plant.__wrapped__(sm) if hasattr(CF.make_small_sbr_plant,'__wrapped__') else CF.make_small_sbr_plant.__pytest_wrapped__.obj(sm)
for f in("batch","storage","continuous"):
    P=make(f,initial_fraction=.45); go(f"sbr {f}[s]",P,P.initial_state(),[0.,3.,13.,22.,30.,60.],rts=(1e-4,1e-6,1e-8,1e-9))
# options on the recycle plant
P,y=fbrecycle("d",True); p=P.default_parameters(); k=[n for n in P.parameter_names() if n.endswith((".muH","mu_H",".bH","b_H"))][:2] or P.parameter_names()[:2]; te=jnp.asarray([.2,.6,1.]); 
print(k)
f=lambda q,yy=y:np.asarray(P.solve((0.,1.),te,q,y0=yy,rtol=1e-9,integrator=I()).state)
fd=np.stack([(f(p.at[P.parameter_index(n)].multiply(1+1e-4))-f(p.at[P.parameter_index(n)].multiply(1-1e-4)))/(2e-4*float(p[P.parameter_index(n)])) for n in k],-1)
for lab,kw in {"default":{},"dtmax=.01":dict(dtmax=.01),"factormax=5":dict(factormax=5.),"factormax=1.2":dict(factormax=1.2),"sens_rtol=1e-3":dict(sens_rtol=1e-3),"sens_rtol 1e-9":dict(sens_rtol=1e-9),"noctl":dict(sens_error_control=False),"rtol1e-3":dict(rtol=1e-3),"rtol1e-9":dict(rtol=1e-9),"atol tiny":dict(atol=1e-12),"atol0":dict(atol=0.),"max_steps 10":dict(max_steps=10)}.items():
    s=run(f"opt {lab}",lambda:P.solve_sensitivity(p,k,t_span=(0.,1.),t_eval=te,y0=y,settings=PS(**kw))[2])
    if s is not None: print("     S vs FD",cmpr(s,fd), "norm",np.linalg.norm(s-fd)/np.linalg.norm(fd),flush=True)
# late start (influent is held after its record): same autonomous plant at t0=0 and at late clocks
from aquakin.plant import CSTRUnit
m=aquakin.load_model("precipitation_metal_phosphate_bounded"); C=m.concentrations({"S_Fe3":5.,"S_PO4":4.})
for u,t0 in(("d",0.),("d",1000.),("d",20000.),("d",-5.),("s",1.7e9)):
    D={"d":1.,"s":86400.}[u]
    Q=Plant("l",time_unit=u); Q.add_unit(CSTRUnit("t",model=m,volume=1000.,input_port_names=["i"],conditions={"pH":6.,"T":298.15}))
    Q.add_influent("f",InfluentSeries.constant(m,{n:float(C[i]) for n,i in m.species_index.items()},Q=50.),to="t.i")
    a=run(f"late {u} t0={t0:g} ff",lambda:Q.solve((t0,t0+2.*D),jnp.asarray([t0+2.*D]),Q.default_parameters(),y0=C,forward_fast=True,integrator=I(max_steps=30000)).state)
    if a is not None:
        if t0==0: base=a
        print("     vs t0=0:",cmpr(a,base))
save("opts")
