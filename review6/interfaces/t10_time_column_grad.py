"""One-model plant, no recycle, no interface: four asm1 tanks in series (52 states), a feed constant for T1
days, then changing linearly over RAMP days. d(SNH in tank 4 at T1+3 d)/d(parameter), default settings.
RIGHT: central finite differences of plant.solve at two step sizes, and the reverse mode with
colored_jacobian=False, which agree with each other."""
import sys, aquakin, jax, numpy as np, jax.numpy as jnp
from aquakin import IntegratorConfig
ramp=float(sys.argv[1]) if len(sys.argv)>1 else 1.0
t1=float(sys.argv[2]) if len(sys.argv)>2 else 5.0
a=aquakin.load_model("asm1")
F0=dict(SI=30.,SS=69.5,XI=51.2,XS=202.32,XB_H=28.17,XB_A=1.,SNH=31.56,SND=6.95,XND=10.59,SALK=7.)
F1={**F0,"SS":150.,"SNH":50.,"XS":350.}
C=np.array([[F.get(s,0.) for s in a.species] for F in(F0,F0,F1,F1)])
p=aquakin.Plant("p",time_unit="d")
for i in range(4):
    p.add_unit(aquakin.CSTRUnit(f"t{i}",a,volume=300.,input_port_names=["in"],conditions={"T":293.15},aeration=aquakin.Aeration(kla=120.)))
p.add_influent("f",aquakin.InfluentSeries(t=np.array([0,t1,t1+ramp,60.]),Q=np.full(4,1000.),C=C,model=a),to="t0.in")
for i in range(3): p.connect(f"t{i}",f"t{i+1}")
v0=p.default_parameters(); T=t1+3.
def f(v,**k):
    z=p.solve(t_span=(0,T),t_eval=jnp.asarray([T]),params=v,rtol=1e-8,**k); return p._split_state(z.state[-1])["t3"][a.species_index["SNH"]]
ks=("asm1.muA","asm1.muH","asm1.kh","asm1.bH"); ix=[p.parameter_index(k) for k in ks]
print("ramp",ramp,"decision",p.colored_jacobian_decision() if hasattr(p,"colored_jacobian_decision") else "")
fd=lambda h:np.array([(float(f(v0.at[i].multiply(1+h)))-float(f(v0.at[i].multiply(1-h))))/2/h/float(v0[i]) for i in ix])
print("params   ",ks)
print("GOT reverse (default)  ",np.asarray(jax.grad(f)(v0))[ix],flush=True)
b=p._colored._adjoint_builder; rf=b[4]
if rf is not None:
    pat=np.asarray(rf.pattern)!=0; col=np.asarray(rf.color_of)
    print("time column of the pattern: entries",int(pat[:-1,-1].sum()),"columns sharing its colour",int((col==col[-1]).sum()-1))
print("reverse, dense Jacobian",np.asarray(jax.grad(lambda v:f(v,integrator=IntegratorConfig(colored_jacobian=False)))(v0))[ix],flush=True)
print("RIGHT fd 1e-2",fd(1e-2)); print("RIGHT fd 1e-3",fd(1e-3))
