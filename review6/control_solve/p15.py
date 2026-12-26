from mbr_with_its_own_recirculation import *
from aquakin.plant.influent import InfluentExpression
for lab, was in (("fixed was", None), ("scheduled was", "5+1*sin(2*pi*t)")):
    p = build(W=90.); p.influents["feed"] = InfluentExpression(m, Q="100+40*sin(2*pi*t)", composition={"A": 100., "S": 10.})
    if was: p.units["sl"].output_port_flows["was"] = was
    try:
        s = p.solve((0., 1.), t_eval=jnp.linspace(0, 1, 9)); print(lab, "ras GOT", np.asarray(p.stream(s, "sl.ras").Q), "RIGHT 90-was; Q", np.asarray(p.stream(s, "mbr.permeate").Q))
    except Exception as e: print(lab, type(e).__name__, str(e)[:300])
