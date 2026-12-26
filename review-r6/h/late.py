"""d(SNH)/d(muA) of a plant whose feed or pump is constant, then changes days later: default reverse mode against finite differences."""
import warnings; warnings.simplefilter("ignore")
import sys, jax, jax.numpy as jnp, numpy as np, aquakin
from aquakin.plant import *
A=aquakin.load_model("asm1"); print("0.6.0" if "pkg060" in aquakin.__file__ else "main", flush=True)
def plant(n,when,what):
    p=Plant("p",time_unit="d")
    for i in range(n): p.add_unit(CSTRUnit(f"t{i}",A,volume=500.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(kla=120.)))
    for i in range(n-1): p.connect(f"t{i}.out",f"t{i+1}.in")
    t=jnp.array([0.,when,when+2.,20.]); up=jnp.array([1.,1.,2.,2.])
    base=A.concentrations({"SS":60.,"SNH":30.,"XS":100.,"XB_H":30.,"XB_A":2.,"SALK":7.})
    Q=300.*(up if what=="Q" else jnp.ones(4)); C=base[None,:]*(up if what=="C" else jnp.ones(4))[:,None]
    p.add_influent("f",InfluentSeries(t=t,Q=Q,C=C,model=A),to="t0.in"); return p
for n,when,what in ((4,5.,"C"),(4,5.,"Q"),(8,5.,"C")):
    p=plant(n,when,what); q=p.default_parameters(); i=p.parameter_index("asm1.muA"); y0=p.initial_state()
    def f(v,**k): 
        s=p.solve(t_span=(0.,10.),t_eval=jnp.array([10.]),params=q.at[i].set(v),y0=y0,**k); return p.stream(s,f"t{n-1}.out",q.at[i].set(v)).C[-1,A.species_index["SNH"]]
    v=float(q[i]); h=1e-3*v; tight=dict(rtol=1e-8)
    fd=(float(f(v+h,**tight))-float(f(v-h,**tight)))/(2*h)
    out=[]
    for name,k in (("default",{}),("dense",dict(integrator=aquakin.IntegratorConfig(colored_jacobian=False)))):
        try: out.append(f"{name} {float(jax.grad(lambda v: f(v,**k))(v)):.4f}")
        except Exception as e: out.append(f"{name} {type(e).__name__}: {str(e)[:80]}")
    print(n,"tanks,",what,"changes at day",when,"FD",round(fd,4),*out,flush=True)
