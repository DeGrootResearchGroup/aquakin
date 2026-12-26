"""Changing a reactor's public settings after a solve: honoured, ignored, or served stale. Right: a reactor built with the value."""
from common import *
m=fx("simple_model"); c=m.default_conditions(); y=jnp.array([1.,0.]); S=SolverSettings(rtol=1e-8)
def bio(**k): 
    d=dict(n_layers=3,thickness=1e-3,area_per_volume=100.,diffusivity=2e-2,boundary_layer=1e-4,feed=jnp.array([1.,0.]),dilution_rate=5e4,biofilm_reactions=["A_to_B"],settings=S); d.update(k); return BiofilmReactor(m,c,**d)
g=lambda r:round(float(r.solve(y,(0.,30.)).C[-1,0]),6)
for name,v in (("area_per_volume",1000.),("dilution_rate",1e3),("thickness",2e-3),("clamp_bulk",True)):
    a=bio(); b0=g(a); setattr(a,name,v); after=g(a); b=bio(); setattr(b,name,v); before=g(b); print("biofilm",name,"| set after a solve:",after,"| set before the first solve:",before,"| right",g(bio(**{name:v})),"| unedited",b0)
h=lambda r:round(float(r.solve(jnp.zeros(2),(0.,15.),inlet={"A":1.}).C[-1,0]),6)
D=lambda **k:DispersedFlowReactor(m,c,AxialGeometry(k.pop("length",5.),20),k.pop("velocity",.5),dispersion=.2,settings=S)
for name,v in (("velocity",1.),("length",8.)):
    a=D(); b0=h(a); setattr(a,name,v); print("dispersed",name,"set:",h(a),"right",h(D(**{name:v})),"unedited",b0)
P=lambda **k:PlugFlowReactor(m,c,3,k.get("length",5.),k.get("velocity",.5),settings=S)
for name,v in (("velocity",1.),("length",8.)):
    a=P(); q=lambda r:round(float(r.solve(y).C[-1,0]),6); b0=q(a); setattr(a,name,v); print("pfr",name,"set:",q(a),"right",q(P(**{name:v})),"unedited",b0)
