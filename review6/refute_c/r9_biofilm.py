"""Biofilm: each public attribute edited before / after a first solve, against a reactor built with the value; and the same on a dispersed/
tanks/PFR reactor is in r2. Also whether a reused reactor's two answers differ (order dependence)."""
from m import *
m=mk(.2,"1/d"); c=aq.SpatialConditions(fields={}); S=aq.SolverSettings(rtol=1e-8)
def B(**k): return aq.BiofilmReactor(m,c,**{**dict(n_layers=4,thickness=5e-4,area_per_volume=200.,diffusivity=1e-4,boundary_layer=1e-4,feed=jnp.array([1.,0.]),dilution_rate=2.,settings=S),**k})
g=lambda r:round(float(r.solve(Y*.2,(0.,2.)).C[-1,0]),6)
print("unedited",g(B()))
for n,v in (("area_per_volume",2000.),("thickness",2e-3),("dilution_rate",.5),("clamp_bulk",True),("n_layers",8)):
    a=B(); g(a); setattr(a,n,v); b=B(); setattr(b,n,v); print(n,"| edited after a solve",T(lambda:g(a)),"| edited before",T(lambda:g(b)),"| built",g(B(**{n:v})))
