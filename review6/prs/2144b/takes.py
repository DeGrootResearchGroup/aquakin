"""Does the option reach each route? Each value/gradient, default against ON, exact difference; then switching back and forth on one object."""
import sys,warnings; warnings.simplefilter("ignore"); sys.path.insert(0,"../2123")
import aquakin,jax,jax.numpy as jnp,numpy as np
from aquakin import *
import battery as Q
print(aquakin.__file__); D=DifferentiationConfig; I=IntegratorConfig; ON=I(reuse_jacobian=True); FW=D(mode="forward",method="through_solve"); TH=D(method="through_solve")
for n in (1,4):
    p=Q.line(Q.ser([0,.5,.8,60],Q=[1000,1000,2000,2000]),n=n); v0=p.default_parameters(); T=1.2; p.initial_state(); j=p._state_layout["t0"][0]+Q.a.species_index["SNH"]; k=p.parameter_index("asm1.muA")
    s=lambda v,i,d=D(),**q:p.solve((0,T),jnp.array([T]),params=v,integrator=i,diff=d,**q).state[-1,j]
    seq=[(l,np.asarray(p.solve((0,T),jnp.array([.6,T]),params=v0,integrator=i).state)) for l,i in (("off",I()),("on",ON),("off",I()),("on",ON),("off",I()))]
    a=dict(); [a.setdefault(l,x) for l,x in seq]; print(n,"tank(s): plain solve on-off",np.abs(a["on"]-a["off"]).max(),"| switched back and forth: every off equal",all(np.array_equal(x,a["off"]) for l,x in seq if l=="off"),"every on equal",all(np.array_equal(x,a["on"]) for l,x in seq if l=="on"),flush=True)
    for l,d in (("stable",D()),("through",TH)):
        r=[jax.value_and_grad(lambda v:s(v,i,d))(v0) for i in (I(),ON,I(),ON)]
        print("   ",l,"value on-off",float(r[1][0]-r[0][0]),"grad on-off",float(np.abs(r[1][1]-r[0][1]).max()),"repeat equal",np.array_equal(r[0][1],r[2][1]),np.array_equal(r[1][1],r[3][1]),"value = plain solve off",float(r[0][0])-a["off"][-1,j],"on",float(r[1][0])-a["on"][-1,j],flush=True)
    t=[float(jax.jvp(lambda v:s(v,i,FW),(v0,),(jnp.zeros_like(v0).at[k].set(1.),))[1]) for i in (I(),ON,I())]; print("    forward grad on-off",t[1]-t[0],"back",t[2]==t[0],flush=True)
# one reactor object cannot change its settings; two reactors of one model
m=Q.a; C0=m.concentrations({"SO":2.,"SNH":20.,"SS":60.,"XB_H":2000.,"XB_A":100.,"XS":100.,"SALK":7.}); R=[BatchReactor(m,m.default_conditions(),settings=SolverSettings(integrator=i)) for i in (I(),ON)]
f=lambda r:np.asarray(r.solve(C0,(0,.3),jnp.array([.1,.3])).C); x=[f(R[0]),f(R[1]),f(R[0]),f(R[1])]; print("reactors on-off",np.abs(x[0]-x[1]).max(),"repeats",np.array_equal(x[0],x[2]),np.array_equal(x[1],x[3]))
import dataclasses
r=BatchReactor(m,m.default_conditions()); u=f(r)
try:
    r.settings=SolverSettings(integrator=ON); w=f(r); print("reactor.settings replaced: gives the ON answer",np.array_equal(w,x[1]),"or the old one",np.array_equal(w,u))
except Exception as e: print("reactor.settings cannot be replaced:",type(e).__name__,str(e)[:100])
