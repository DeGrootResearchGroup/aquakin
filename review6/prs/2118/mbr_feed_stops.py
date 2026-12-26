"""Alone: feed -> anoxic -> MBR(draws 405) -> splitter(wastes 5, returns the rest) -> anoxic; feed 100, then below 5.
RIGHT by water balance: constant-volume tanks, so permeate + waste = feed at every instant."""
import warnings; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp
from aquakin.plant import Plant, CSTRUnit, SetpointSplitter, MBRUnit
from aquakin.plant.influent import InfluentSeries
print(aquakin.__file__)
m=aquakin.load_model_from_file("/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/simple_model.yaml")
def plant(Q,settings,rem,draw=405.):
    p=Plant("p",time_unit="s")
    p.add_unit(CSTRUnit("anoxic",m,500.,["feed","return"],conditions={"T":293.15}))
    p.add_unit(MBRUnit("mbr",m,1000.,waste_flow=draw,conditions={"T":293.15}))
    p.add_unit(SetpointSplitter("sl",m,settings,remainder_port=rem))
    p.add_influent("f",InfluentSeries(t=jnp.array([0.,1000.]),Q=jnp.array([Q,Q]),C=jnp.array([[1.,0.]]*2),model=m),to="anoxic.feed")
    p.connect("anoxic","mbr"); p.connect("mbr.waste","sl"); p.connect("sl.return","anoxic.return"); return p
for name,s,rem in (("waste fixed at 5, rest returned",{"waste":5.},"return"),("return fixed at 400, rest wasted",{"return":400.},"waste")):
  for Q in (100.,5.,4.9,3.,0.):
    p=plant(Q,s,rem)
    try:
        o=p.outputs_at(0.,p.initial_state()); q=lambda k:float(o[k].Q)
        f=[q(("anoxic","out")),q(("mbr","waste")),q(("mbr","permeate")),q(("sl","waste")),q(("sl","return"))]
        txt="anoxic %.4g draw %.4g permeate %.4g waste %.4g return %.4g"%tuple(f)+f"; GOT permeate+waste {f[2]+f[3]:.4g} RIGHT {Q}"
    except Exception as e: txt=f"outputs_at {type(e).__name__}: {str(e)[:120]}"
    try: sol=p.solve((0,20.),t_eval=jnp.array([0.,20.])); r="solve ok"
    except Exception as e: r=f"solve {type(e).__name__}: {str(e)[:400]}"
    print(f"{name}, feed {Q}: {txt}\n     {r}")
