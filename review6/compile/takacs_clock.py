"""Takacs clarifier on an hourly plant: solve once with default settling, then set settling_params in m/h.
RIGHT: a plant built with those settings. Live plant, compiled plant and the saved flowsheet are compared with it."""
import warnings; warnings.simplefilter("ignore")
import numpy as np, jax.numpy as jnp, aquakin, sys, tempfile, os
from aquakin.plant import *
from tests.one_unit_plants import one_unit_plant, CASES
from aquakin.plant.takacs import _BSM1_TAKACS_DEFAULTS as D
new={k:float(v) for k,v in D.items()}; new["v0"]=D["v0"]/24*0.5; new["vmax"]=D["vmax"]/24*0.5
def mk(sp=None):
    p=one_unit_plant("clarifier",clock="h").plant
    u=p.units["u"]
    return p
p=mk(); 
print("settings",CASES["clarifier"],p.units["u"].settling_params is not None)
rhs=lambda q:np.asarray(q.derivative(q.initial_state()+0.0*1))
def sludge(q):
    s=q.solve((0.,24.),t_eval=jnp.array([0.,24.])); return float(np.asarray(q.stream(s,"u.underflow").C)[-1].sum()), float(np.asarray(q.stream(s,"u.overflow").C)[-1].sum())
print("default",sludge(p))
p.units["u"].settling_params=dict(new)
print("GOT live after edit  ",sludge(p)," scale",p.units["u"]._velocity_scale)
c=p.compile(); print("GOT compiled          ",sludge(c)," scale",c.units["u"]._velocity_scale)
f=mk(); f.units["u"].settling_params=dict(new); f.units["u"].__post_init__()
print("RIGHT built that way  ",sludge(f))
f.to_spec(tempfile.mkdtemp()+"/p.yaml")
q=Plant.from_spec(p.to_spec()); print("saved and reopened    ",sludge(q))
