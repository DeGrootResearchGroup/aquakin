import warnings,tempfile,os; warnings.simplefilter("ignore")
import aquakin, numpy as np, jax.numpy as jnp
d=tempfile.mkdtemp(dir=".")
def load(t,n=[0]):
    n[0]+=1; f=os.path.join(d,f"m{n[0]}.yaml"); open(f,"w").write(t); return aquakin.load_model_from_file(f)
def run(tag,fn):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: x=fn()
        except Exception as e: x=(type(e).__name__,str(e)[:300])
    print(tag,x,"| warn",[str(i.message)[:160] for i in w if "unclosed" not in str(i.message)][:3],flush=True)
def cel(u,rate,par):
    m=load(f'''
model: {{name: a}}
species: [{{name: A, units: g/m3, default_concentration: 1.0}}]
conditions: [{{name: T, units: "{u}", default: 20.0}}]
parameters: {par}
reactions: [{{name: r, rate: "{rate}", stoichiometry: {{A: -1}}}}]
''')
    p=aquakin.Plant("p",time_unit="d"); p.add_unit(aquakin.CSTRUnit("t",m,volume=1.,input_port_names=["in"],conditions={"T":20.})); p.add_influent("f",m.influent({"A":1.},Q=1.),to="t.in")
    return p.check_units().summary()
for u in ("deg C","degF"):
    run(u+" arrhenius",lambda:cel(u,"arrhenius(A0, Ea)*[A]","{A0: {value: 8.0e+8, units: 1/d}, Ea: {value: 50000.0, units: J/mol}}"))
    run(u+" theta",lambda:cel(u,"k*[A]","{k: {value: 1.0, units: 1/d, temperature: {theta: 1.07, ref_T: 20.0}}}"))
print("== biofilm steady, same physics on two clocks")
for tu,f in (("d",1.),("s",1/86400)):
    m=load('''
model: {name: c}
species: [{name: S, units: g/m3, default_concentration: 50.0, phase: soluble}]
parameters: {k: {value: %r, units: 1/%s}}
reactions: [{name: g, rate: "k*[S]", stoichiometry: {S: -1}}]
'''%(0.2*f,tu))
    for D in (0.1,):
        r=aquakin.integrate.biofilm.BiofilmReactor(m,m.default_conditions(),n_layers=3,thickness=1e-3,area_per_volume=100.,diffusivity=1e-4,boundary_layer=1e-4,soluble_mask=np.array([True]),feed=jnp.array([100.]),dilution_rate=D)
        for w0 in (0.,20.):
            run(f"{tu} warmup {w0}",lambda:(lambda s:(float(s.C[0,0]),bool(s.converged)))(r.steady_state(jnp.array([50.]),m.default_parameters(),warmup=w0)))
print("hand (thin film, 10% film volume): ~",100*.1/(.1+.2*1.1))
print("== asm1, nitrifiers seeded low, d vs s; 4 d HRT 20C")
a=aquakin.load_model("asm1"); ix=a.species_index
feed={"SI":30.,"SS":69.5,"XI":51.2,"XS":202.32,"XB_H":28.17,"SNH":31.56,"SND":6.95,"XND":10.59,"SALK":7.}
for tu,f in (("d",1.),("s",1/86400)):
    p=aquakin.Plant("p",time_unit=tu); p.add_unit(aquakin.CSTRUnit("t",a,volume=4000.,input_port_names=["in"],conditions={"T":293.15},aeration=aquakin.Aeration(kla=100.*f))); p.add_influent("f",a.influent(feed,Q=1000.),to="t.in")
    for seed in (None,1.,.01):
        y=p.initial_state()
        if seed: y=y.at[ix["XB_A"]].set(seed)
        g=lambda r:({k:round(float(r.state[ix[k]]),2) for k in ("SNH","SNO","XB_H","XB_A")},bool(r.converged),r.method)
        run(f"{tu} seed {seed} PTC",lambda:g(p.steady_state(y0=y)))
        run(f"{tu} seed {seed} FWD",lambda:g(p.run_to_steady_state(y0=y,max_time=1000/f)))
