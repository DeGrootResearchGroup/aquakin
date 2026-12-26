"""An asm1 plant (g/m3) fed by an influent written on asm1 in kg COD/m3 (same name, other
units: connect inserts UnitScalingTranslator). RIGHT: the same plant fed in g; closed
balance; COD in = Q * total COD * days, by hand."""
import dataclasses, numpy as np, aquakin, sys, jax.numpy as jnp
a=aquakin.load_model("asm1")
kg={s:("kgCOD/m3" if "COD" in u else u) for s,u in a.species_units.items()}
akg=dataclasses.replace(a,species_units=kg)
feed=dict(SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,XB_A=1.,SNH=31.56,SND=6.95,XND=10.59,SALK=7.)
fk={s:(v/1000 if "COD" in a.species_units[s] else v) for s,v in feed.items()}
def run(m,f):
    p=aquakin.Plant("p",time_unit="d")
    p.add_unit(aquakin.CSTRUnit("t",a,volume=2000.,input_port_names=["in"],conditions={"T":293.15},aeration=aquakin.Aeration(kla=100.)))
    p.add_influent("f",m.influent(f,Q=1000.),to="t.in")
    print(type(p.connections[0].translator).__name__)
    s=p.solve(t_span=(0,10),t_eval=np.linspace(0,10,101))
    mb=p.mass_balance(s); print(mb.summary())
    print({q:(mb[q].inflow, mb[q].outflow,mb[q].relative_imbalance) for q in ("COD","N")})
    try:
        e=p.evaluate(s); print(str(e.summary() if hasattr(e,"summary") else e)[:1500])
    except Exception as x: print("evaluate",type(x),x)
    return np.asarray(s.state[-1])
A=run(a,feed);B=run(akg,fk); print("states same",np.abs(A-B).max())
print("hand COD in", 10*1000*sum(feed[s] for s in "SI SS XI XS XB_H XB_A".split()), "N in",10000*(31.56+6.95+10.59+.086*29.17+.06*51.2))
