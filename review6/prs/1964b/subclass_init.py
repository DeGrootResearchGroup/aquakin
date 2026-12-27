"""Alone: a user's subclass of a shipped unit with its own __init__ signature. Solves on both trees; plant.compile() must give the same number (the docstring: only a unit that cannot be copied is refused)."""
import warnings, copy; warnings.simplefilter("ignore")
import aquakin, jax.numpy as jnp
from aquakin.plant import *
print(aquakin.__file__); m=aquakin.load_model("asm1")
class MyTank(CSTRUnit):
    def __init__(self,name,volume,leak=0.): super().__init__(name=name,model=m,volume=volume,input_port_names=["in"],conditions={"T":293.15}); self.leak=leak
class MyClarifier(IdealClarifier):
    def __init__(self,name): super().__init__(name,m,underflow_Q=100.)
def run(u,inp):
    p=Plant("p",time_unit="d"); p.add_unit(u); p.add_influent("f",InfluentSeries.constant(m,Q=1000.,SS=60.,XB_H=50.,SNH=25.,SALK=7.),to=inp)
    if not u.state_size: p.add_unit(CSTRUnit("t",m,100.,["in"],conditions={"T":293.15})); p.connect("c.overflow","t.in")
    s=p.solve((0,.1),t_eval=jnp.array([0.,.1])); print(type(u).__name__,"solve",float(s.state[-1,1]),"deepcopy of the unit works:",type(copy.deepcopy(u,{id(m):m})).__name__)
    if hasattr(p,"compile"):
        try: print("   compiled",float(p.compile().solve((0,.1),t_eval=jnp.array([0.,.1])).state[-1,1]))
        except Exception as e: print("   compile GOT",type(e).__name__,e)
run(MyTank("a",500.),"a.in"); run(MyClarifier("c"),"c")
