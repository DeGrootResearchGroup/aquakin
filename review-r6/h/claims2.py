"""What the Upgrading page may say about changes merged on 26 and 27 December: run on 0.6.0 and on main."""
import warnings, io, sys; warnings.simplefilter("ignore")
import numpy as np, jax.numpy as jnp, aquakin, tempfile, pathlib
from aquakin.plant import *
print("VERSION", "0.6.0" if "pkg060" in aquakin.__file__ else "main", flush=True)
def case(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: r=f()
        except Exception as e: r=f"RAISED {type(e).__name__}: {str(e)[:230]}"
    print(f"[{f.__name__}] {r}"[:700]); [print("    warn:",m[:200]) for m in sorted({str(x.message) for x in w if "x64" not in str(x.message)})]; sys.stdout.flush()
A=aquakin.load_model("asm1"); D=pathlib.Path(tempfile.mkdtemp())
Y="""model: {{name: m, version: "1", description: d, references: []}}
species: [{{name: S, description: s, units: g/m3, default_concentration: 0.0}}]
reactions:
  - {{name: r, description: a, rate: "k*[S]", parameters: {{k: {{value: 12.0, units: "{u}"}}}}, stoichiometry: {{S: -1}}}}
"""
@case
def per_day_spelled_on_an_hourly_plant():
    out={}
    for u in ("1/d","1/day"):
        (D/"m.yaml").write_text(Y.format(u=u)); m=aquakin.load_model_from_file(str(D/"m.yaml"))
        p=Plant("p",time_unit="h"); p.add_unit(CSTRUnit("t",m,volume=100.,input_port_names=["in"])); p.add_influent("f",InfluentSeries.constant(m,Q=100.,S=10.,units={"Q":"m3/d"}),to="t.in")
        out[u]=round(float(p.steady_state().state[0]),4)
    return out,"right 10/13 = 0.769"
R=aquakin.BatchReactor(A,A.default_conditions()); T=jnp.array([.02,.05,.1])
@case
def whole_number_start():
    m=aquakin.load_model_from_file("/home/user/aquakin/tests/fixtures/simple_model.yaml") if 0 else None
    (D/"n.yaml").write_text(Y.format(u="1/d")); m=aquakin.load_model_from_file(str(D/"n.yaml")); r=aquakin.BatchReactor(m,m.default_conditions()); t=jnp.array([.05,.1,.2])
    y=7.6*jnp.exp(-12.*t); out={}
    for n,C0 in (("float",np.array([5.])),("int",np.array([5]))):
        f=aquakin.calibrate(r,C0,y,t,["k"] if "k" in m.param_index else [list(m.param_index)[0]],observed_species=["S"],free_ic=aquakin.FreeICConfig(["S"],bounds=(.1,100.)),laplace=False,priors=None)
        out[n]=(dict((k,round(v,3)) for k,v in f.params_named.items()),f.ic_named,f.converged)
    return out,"made with k 12, S0 7.6"
@case
def band_in_minutes():
    t=jnp.array([10.,30.,60.]); y=R.solve(A.default_concentrations(),t_span=(0.,1/24),t_eval=t/1440).C_named("SNH")*1.01
    f=aquakin.calibrate(R,A.default_concentrations(),y,t,["muA"],observed_species=["SNH"],time_unit="min",loss="nll",sigma=.5)
    b=f.predictive_band(t_eval=t,n_samples=20) if 0 else None
    import inspect; return str(inspect.signature(f.predictive_band))[:200]
@case
def clarifier_without_factors():
    M=aquakin.load_model("asm2d"); X=[s for s in M.species if s.startswith("X")]
    p=Plant("p",time_unit="d"); p.add_unit(TakacsClarifier("c",M,area=1500.,height=4.,underflow_Q=100.,particulate_species=X)); p.add_influent("f",InfluentSeries.constant(M,Q=500.),to="c.inlet")
    c=p.check() if hasattr(p,"check") else None; return "check ok" if c is not None and c.ok else c, [str(x)[:260] for x in getattr(c,"warnings",[])]
@case
def edits():
    p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit("tank",A,volume=1000.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(do_setpoint=2.)))
    p.add_influent("f",InfluentSeries.constant(A,Q=500.,SS=60.,SNH=30.,XB_A=5.,XB_H=50.,SALK=7.),to="tank.in"); s=p.solve(t_span=(0.,1.)); a=float(s.C_named("tank","SO")[-1])
    c=[u for u in p.units if u!="tank"]; 
    try: p.units[c[0]].setpoint=4.; return a,c,float(p.solve(t_span=(0.,1.)).C_named("tank","SO")[-1])
    except Exception as e: return a,c,f"{type(e).__name__}: {str(e)[:200]}"
