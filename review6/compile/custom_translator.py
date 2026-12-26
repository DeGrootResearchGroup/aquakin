"""A user's own translator (a plain class, as the StateTranslator protocol asks for) changed after plant.compile().
Feed A=100 at 10 m3/d, translator multiplies by f, tank 100 m3, k=2/d. RIGHT: steady A = f*1000/210; compiled at f=0.5, so 2.38095 whatever is done to the live plant."""
import warnings; warnings.simplefilter("ignore")
import sys; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/units")
from common import tiny, np, jnp, jax, aquakin
from aquakin.plant import *
M=tiny()
class Tr:
    source_model=M; target_model=M
    def __init__(self,f): self.f=f
    def translate(self,C_source,digester_pH=None): return C_source*self.f
def tank(n): return CSTRUnit(name=n,model=M,volume=100.,input_port_names=["in"],conditions={"T":293.15})
for solved in(False,True):
    p=Plant("p",time_unit="d"); p.add_unit(tank("a")); tr=Tr(.5); p.add_influent("f",M.influent({"A":100.},Q=10.),to="a.in",translator=tr)
    s=lambda P:float(P.steady_state().state[0]); d=lambda P:float(P.steady_state(tol=1e-9).state[0])
    c=p.compile()
    if solved: print("before",s(c))
    tr.f=.9
    print("compiled solved before the edit:",solved,"| RIGHT 2.38095 | GOT compiled",s(c),"and with another tolerance",d(c),"| live (right 4.28571)",s(p))
