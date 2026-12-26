"""Plant.steady_state / run_to_steady_state on a plant whose clock is seconds return a wrong state as converged."""
import warnings, tempfile, os; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp
M='''
model: {name: chemostat}
species:
  - {name: S, units: g/m3, default_concentration: 50.0}
  - {name: X, units: g/m3, default_concentration: 20.0}
parameters:
  mu: {value: 0.3, units: 1/d}
  b: {value: 0.02, units: 1/d}
  K: {value: 10.0, units: g/m3}
clip_negative_states: true
reactions:
  - {name: g, rate: "mu*monod([S],K)*[X]", stoichiometry: {S: -2, X: 1}}
  - {name: d, rate: "b*[X]", stoichiometry: {X: -1}}
'''
f=os.path.join(tempfile.mkdtemp(),"m.yaml"); open(f,"w").write(M); m=aquakin.load_model_from_file(f)
S=0.12*10/0.18; print(f"hand: S = {S:.3f}, X = {0.1*(300-S)/0.24:.3f}")
for tu,s in (("d",86400),("min",60),("s",1)):
    p=aquakin.Plant("p",time_unit=tu)
    p.add_unit(aquakin.CSTRUnit("t",m,volume=2000.,input_port_names=["in"]))
    p.add_influent("f",m.influent({"S":300.},Q=200.,T=293.15),to="t.in")   # 200 m3/d (model clock): D = 0.1/d
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        for y0 in (None,jnp.array([300.,1.])):
            r=p.steady_state(y0=y0); print(tu,"steady_state      ",np.round(np.asarray(r.state),3),"converged",bool(r.converged),f"residual {float(r.residual):.1e}")
        r=p.run_to_steady_state(max_time=1000*86400/s); print(tu,"run_to_steady_state",np.round(np.asarray(r.state),3),"converged",bool(r.converged),f"stopped at {r.time*s/86400:.1f} d")
        r=p.steady_state(tol=1e-6*s/86400); print(tu,"  tol scaled to the clock",np.round(np.asarray(r.state),3),bool(r.converged))
        print("   warnings:",[str(x.message)[:90] for x in w])
a=aquakin.load_model("asm1"); n=a.species_index
feed={"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,"SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}
for tu,s in (("d",86400),("s",1)):
    p=aquakin.Plant("p",time_unit=tu)
    p.add_unit(aquakin.CSTRUnit("t",a,volume=12000.,input_port_names=["in"],conditions={"T":293.15},aeration=aquakin.Aeration(kla=100.*s/86400)))
    p.add_influent("f",a.influent(feed,Q=1000.,T=293.15),to="t.in")
    r=p.run_to_steady_state(max_time=1000*86400/s)
    print("asm1, HRT 12 d, clock",tu,{k:round(float(r.state[n[k]]),2) for k in ("SNH","SNO","XB_H","XB_A")},bool(r.converged),f"stopped at {r.time*s/86400:.0f} d")
