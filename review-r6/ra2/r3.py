# second-clock plants whose own time is seconds, slow tanks on a seconds clock; reactors; washout
import warnings,tempfile,os,math; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp
d=tempfile.mkdtemp(dir=".")
def load(t,n=[0]):
    n[0]+=1; f=os.path.join(d,f"m{n[0]}.yaml"); open(f,"w").write(t); return aquakin.load_model_from_file(f)
def run(tag,fn):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: x=fn()
        except Exception as e: x=(type(e).__name__,str(e)[:200])
    print(tag,x,"| warn",[str(i.message)[:90] for i in w if "unclosed" not in str(i.message)][:2],flush=True)
DEC='''
model: {name: cl}
species: [{name: Cl, units: mg/L, default_concentration: 0.0}]
parameters: {k: {value: %r, units: 1/s}}
reactions: [{name: d, rate: "k*[Cl]", stoichiometry: {Cl: -1}}]
'''
for name,k,tau in (("contactor 10 min",1e-3,600.),("clearwell 4 h",1e-5,14400.),("reservoir 3 d, k=0.2/d",0.2/86400,259200.)):
    m=load(DEC%k)
    def mk():
        p=aquakin.Plant("p",time_unit="s"); p.add_unit(aquakin.CSTRUnit("t",m,volume=100.,input_port_names=["in"]))
        p.add_influent("f",m.influent({"Cl":2.},Q=100./tau),to="t.in"); return p
    print(name,"exact",2/(1+k*tau))
    run("  PTC",lambda:(lambda r:(float(r.state[0]),bool(r.converged)))(mk().steady_state()))
    run("  FWD",lambda:(lambda r:(float(r.state[0]),bool(r.converged)))(mk().run_to_steady_state(max_time=1e8)))
    run("  TIS3 (exact %.5f)"%(2/(1+k*tau/3)**3),lambda:(lambda r:(float(r.C_named("Cl").ravel()[-1]),bool(r.converged)))(aquakin.TanksInSeries(m,m.default_conditions(),n_tanks=3,residence_time=tau).steady_state({"Cl":2.})))
MON='''
model: {name: c}
species: [{name: S, units: g/m3, default_concentration: 50.0},{name: X, units: g/m3, default_concentration: 20.0}]
parameters: {mu: {value: %r, units: 1/%s}, b: {value: %r, units: 1/%s}, K: {value: 10.0, units: g/m3}}
clip_negative_states: true
reactions:
  - {name: g, rate: "mu*monod([S],K)*[X]", stoichiometry: {S: -2, X: 1}}
  - {name: d, rate: "b*[X]", stoichiometry: {X: -1}}
'''
sec={"d":86400,"h":3600,"min":60,"s":1}
print("Monod exact S",.12*10/.18,"; washout S=300; second case mu .15: S",.12*10/.03)
for mu in (.3,.15):
  for tu in sec:
    f=sec[tu]/86400; m=load(MON%(mu*f,tu,.02*f,tu))
    p=aquakin.Plant("p",time_unit=tu); p.add_unit(aquakin.CSTRUnit("t",m,volume=2000.,input_port_names=["in"])); p.add_influent("f",m.influent({"S":300.},Q=200.*f),to="t.in")
    g=lambda r:(np.round(np.asarray(r.state),3).tolist(),bool(r.converged),r.method)
    for y in (None,[300.,1.],[300.,1e-3]):
        run(f"mu {mu} {tu} PTC y0={y}",lambda:g(p.steady_state(y0=None if y is None else jnp.array(y))))
    run(f"mu {mu} {tu} FWD",lambda:g(p.run_to_steady_state(max_time=1000/f)))
