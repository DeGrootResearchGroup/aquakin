"""Gradient of a tank's outlet by a traced influent flow, in a plant with a pump round a mixer and splitter. RIGHT: central difference."""
import warnings; warnings.simplefilter("ignore")
import sys; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/units")
from common import tiny, np, jnp, jax, aquakin
from aquakin.plant import *
from aquakin.plant.influent import InfluentSeries
print(aquakin.__file__); M=tiny()
def f(Q,loop=True,tol=1e-6):
    p=Plant("p",time_unit="d"); p.add_unit(MixerUnit("mix",["f1","rec"],M)); p.add_unit(SetpointSplitter("sp",M,{"rec":30. if loop else 0.},"out")); p.add_unit(CSTRUnit(name="a",model=M,volume=100.,input_port_names=["in"],conditions={"T":293.15}))
    p.connect("mix","sp"); p.connect("sp.rec","mix.rec"); p.connect("sp.out","a")
    p.add_influent("f1",InfluentSeries(t=jnp.array([0.,2.]),Q=jnp.array([Q,Q]),C=jnp.tile(jnp.array([100.,0,0,7.,0]),(2,1)),model=M),to="mix.f1")
    if len(sys.argv)>1: p=p.compile()
    return p.solve((0.,2.)).state[-1,0]
print("RIGHT",float(f(10.01)-f(9.99))/.02)
for g in (jax.grad,jax.jacfwd):
    try: print("GOT",g.__name__,float(g(f)(10.)))
    except Exception as e: print("GOT",g.__name__,type(e).__name__,str(e)[:90])
