exec(open("up/a.py").read().split("def tkn")[0])
from aquakin.plant.metrics import derived_TSS
import aquakin.plant as AP
for n in ("asm2d","asm3","asm2d_tud"): tr("TSS of default "+n,lambda:(lambda x:float(derived_TSS(x.default_concentrations(),x)))(aquakin.load_model(n)))
def pulse():
    p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit("tank",a1,100.,["in"],conditions={"T":293.15})); t=np.array([0,20.,20.0001,20.01,20.0101,30.]); S=np.array([0,0,1e5,1e5,0,0.]); C=np.zeros((6,len(a1.species))); C[:,a1.species_index["SI"]]=S
    p.add_influent("f",InfluentSeries(t=jnp.asarray(t),Q=jnp.full(6,100.),C=jnp.asarray(C),model=a1),to="tank.in"); s=p.solve((0,30.),t_eval=jnp.array([20.02]),y0=jnp.zeros(len(a1.species))); return float(s.C_named("tank","SI")[-1])
tr("10-min pulse at day 20, SI right after (hand ~990)",pulse)
def cost():
    from aquakin.plant import EvaluationSettings; from aquakin.plant.cost import CostFactors
    p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit("tank",a1,1000.,["in"],conditions={"T":293.15})); p.add_unit(DosingUnit("d",Reagent.from_species(a1,SS=4e5),flow=2.)); p.add_influent("f",InfluentSeries.constant(a1,Q=1000.,SS=100.),to="tank.in"); p.connect("tank","d"); s=p.solve((0,1.),t_eval=jnp.linspace(0,1,5)); e=p.evaluate(s,settings=EvaluationSettings(cost_factors=CostFactors())); return e.dosing,e.cost.carbon_cost,e.cost.opex_per_day
tr("cost of a carbon dose",cost)
def std():
    y="model: {name: s}\nspecies: [{name: A, units: g/m3, default_concentration: 10.0}]\nparameters: {k: {value: 2.5e-4, units: 1/s, transform: none}}\nreactions: [{name: r, rate: \"k*[A]\", stoichiometry: {A: -1}}]\n"; f=tempfile.mktemp(suffix=".yaml"); open(f,"w").write(y); m=aquakin.load_model_from_file(f); R=aquakin.BatchReactor(m,m.default_conditions()); t=np.linspace(500,8000,10); k=2.5e-4; o=10*np.exp(-k*t)+.1*np.random.default_rng(0).normal(size=10)
    r=aquakin.calibrate(R,jnp.array([10.]),jnp.asarray(o),jnp.asarray(t),[m.parameters[0]],observed_species=["A"],loss="nll",sigma=.1,laplace=True,priors=None); J=-t*10*np.exp(-k*t); return float(r.params_named_std[m.parameters[0]]),"RIGHT",.1/np.sqrt((J**2).sum())
tr("std of k=2.5e-4",std)
def dig():
    pass
