import sys,time,resource
import battery as B
from battery import *
from aquakin.plant import InterfaceSettling
print(aquakin.__file__)
p=Plant("p",time_unit="d"); ph=[SBRPhase("fill",.4,feed=True),SBRPhase("react",1.,kla=150.),SBRPhase("settle",.2,settle=True),SBRPhase("decant",.4,decant=True)]
for i in range(2): p.add_unit(CSTRUnit(f"t{i}",a,volume=200.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(kla=120.)))
p.add_unit(SBRUnit("sbr",a,ph,full_volume=1000.,feed_flow=1500.,decant_flow=1500.,settling=InterfaceSettling(v_settle=400.,area=200.),conditions={"T":293.15},feed="storage",storage_volume=1500.))
p.add_influent("f",ser([0,6.3,7,60],Q=[250,250,330,330],C=[lo,lo,hi,hi]),to="t0.in"); p.connect("t0","t1"); p.connect("t1","sbr.feed")
T=8.2; v0=p.default_parameters(); p.initial_state(); j=p._state_layout["sbr"][0]+a.species_index["SNH"]; ix=[p.parameter_index(k) for k in("asm1.muA","asm1.bH","asm1.kh")]
f=lambda v,rtol=1e-6,**k:p.solve((0,T),jnp.asarray([T]),params=v,rtol=rtol,integrator=IntegratorConfig(max_steps=8000,**k)).state[-1,j]
rss=lambda:resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6
t=time.time(); print("value",float(f(v0)),"rss",rss(),"%.0fs"%(time.time()-t),flush=True)
t=time.time(); g=np.asarray(jax.grad(f)(v0)); b=p._colored._adjoint_builder; print("GOT  ",g[ix],"colours",b and b[1:3],"rss",rss(),"%.0fs"%(time.time()-t),flush=True)
i=ix[0]; h=1e-3; print("fd muA",(float(f(v0.at[i].multiply(1+h),1e-7))-float(f(v0.at[i].multiply(1-h),1e-7)))/2/h/float(v0[i]),flush=True)
t=time.time(); d=np.asarray(jax.grad(lambda v:f(v,colored_jacobian=False))(v0)); print("dense",d[ix],"max diff",np.abs(g-d).max()/np.abs(d).max(),"%.0fs"%(time.time()-t),rss())
