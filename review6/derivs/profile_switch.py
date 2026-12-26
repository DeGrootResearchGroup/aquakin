"""Profile over a step() time, as the #1962 refusal advises, with sigma='estimate' and two channels."""
from harness import *; warnings.simplefilter("ignore")
from aquakin.plant import *
from aquakin.plant.influent import InfluentExpression
m=aquakin.load_model_from_file('/home/user/aquakin/tests/fixtures/simple_model.yaml'); K="simple_decay.A_to_B.k"
p=Plant("p",time_unit="s"); p.add_unit(CSTRUnit(name="t",model=m,volume=100.,input_port_names=["in"],conditions={"T":293.15})); p.add_influent("f",InfluentExpression(m,Q=10.,composition={"A":"1+5*step(t-t_on)"},constants={"t_on":7.}),to="t.in")
to=jnp.linspace(1.,15.,15); rng=np.random.default_rng(0); D=np.asarray(p.solve((0.,15.),t_eval=to,rtol=1e-9).state[:,:2])+.02*rng.normal(size=(15,2))
try:
    r=plant_profile_likelihood(p,D,to,[K,"f.t_on"],grid=np.linspace(6.8,7.2,9),profile_param="f.t_on",observables=[("t",["A","B"])],sigma="estimate"); print("ci",r.ci)
except Exception as e: print("RAISED",type(e).__name__,str(e)[:500])
