"""Does filling the time column also cure #2050 (a pump that starts late)? Runs that issue's script with the cure applied."""
import sys, pathlib, aquakin.plant.colored as pc
o=pc.ColoredJacobianManager._build_and_guard
def new(self,*q,extra_pattern,context,**k):
    if "stable_adjoint" in context: extra_pattern=extra_pattern.copy(); extra_pattern[:-1,-1]=True
    return o(self,*q,extra_pattern=extra_pattern,context=context,**k)
pc.ColoredJacobianManager._build_and_guard=new
d=pathlib.Path("../control_solve").resolve(); sys.path.insert(0,str(d)); exec((d/"reverse_gradient_pump_started_later.py").read_text())
