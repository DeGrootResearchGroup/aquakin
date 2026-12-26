"""Reruns c2 with one thing changed: 'unstable' = greedy_color ordered by NumPy's default sort, as in v0.6.0; 'stable' = the stable sort that
cf0d35e3 (#1411) introduced; 'fix' = the pattern's time column filled. usage: c5 what case..."""
import sys, inspect, numpy as np
import aquakin.integrate.colored_jacobian as cj, aquakin.plant.colored as pc
what=sys.argv.pop(1)
if what in("unstable","stable"):
    src=inspect.getsource(cj.greedy_color).replace(', kind="stable")',")")
    if what=="stable": src=src.replace("np.argsort(-conflict.sum(axis=1))",'np.argsort(-conflict.sum(axis=1), kind="stable")')
    ns=dict(vars(cj)); exec("from __future__ import annotations\n"+src,ns); cj.greedy_color=ns["greedy_color"]
else:
    o=pc.ColoredJacobianManager._build_and_guard
    def new(self,*a,extra_pattern,context,**k):
        if "stable_adjoint" in context: extra_pattern=extra_pattern.copy(); extra_pattern[:-1,-1]=True
        return o(self,*a,extra_pattern=extra_pattern,context=context,**k)
    pc.ColoredJacobianManager._build_and_guard=new
print(what,sys.argv[1:],np.__version__)
exec(compile(open(__file__.replace("c5_sort_or_fix","c2_inputs" if not sys.argv[1].startswith("BSM") else "c3_bsm1")).read(),"c",'exec'))
