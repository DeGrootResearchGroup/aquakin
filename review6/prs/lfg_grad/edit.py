"""Edit a plant after its coloured pattern was built: does the pattern follow?"""
from plants import *
from aquakin.integrate.colored_jacobian import materialize_colored_jacobian
from aquakin.integrate.seam import _autonomize
print(aquakin.__file__)
def check(p,l):
    y0=p.initial_state(); v=p.default_parameters(); b=p._colored.adjoint_jacobian_builder(0.,1e-6,1e-6,y0); B=p._colored._adjoint_builder; rhs,s=_autonomize(lambda t,y,q:p._rhs(t,y,q),y0,0.); f=lambda y:rhs(0.,y,v)
    if b is None: print(l,"dense fallback"); return
    y=jnp.asarray(np.r_[np.maximum(np.abs(np.asarray(y0)),.1)*10**np.random.default_rng(0).uniform(-1,1,y0.size),31.]); d=np.asarray(jax.jacfwd(f)(y)); c=np.asarray(materialize_colored_jacobian(B[4],f,y)); pat=np.asarray(B[4].pattern)!=0
    print(f"{l:55s} n={y0.size} missed {int(((d!=0)&~pat).sum())} worst {np.nanmax(np.abs(d-c)/np.maximum(np.abs(d).max(1,keepdims=True),1e-300)):.1e}",flush=True)
p,_=P["far_signal"](); check(p,"law on SNO")
c=p.units["law"]; 
try: c.law=f"step(t-{L})*clip(3*[XI]+[SND],0,5000)"; check(p,"law attribute changed to XI, SND")
except Exception as e: print("law set:",type(e).__name__,str(e)[:150])
p,_=P["recycle"](); check(p,"recycle")
try: p.set_temperature_model(HeatBalanceTemperature()); check(p,"heat balance set after")
except Exception as e: print("heat",type(e).__name__,str(e)[:150])
p.add_unit(CSTRUnit("x",a,volume=100.,input_port_names=["in"],conditions={"T":293.15})); p.connect("pump.out","x"); check(p,"unit added after")
p.units["t3"].aeration=Aeration(kla_signal="q"); p.add_unit(ExpressionController("k",model=a,signal_name="q",law="clip([SNH]*[XB_A],0,300)")); p.connect("t0","k.measured"); check(p,"aeration on another unit's signal after")
