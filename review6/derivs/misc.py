from harness import *; warnings.simplefilter("ignore")
from aquakin.plant import *
from aquakin.plant.influent import InfluentExpression
m=aquakin.load_model_from_file('/home/user/aquakin/tests/fixtures/simple_model.yaml'); K="simple_decay.A_to_B.k"
def one(inf): 
    p=Plant("p",time_unit="s"); p.add_unit(CSTRUnit(name="t",model=m,volume=100.,input_port_names=["in"],conditions={"T":293.15})); p.add_influent("f",inf,to="t.in"); return p
def tr(fn):
    try: fn()
    except Exception as e: print("  RAISED",type(e).__name__,str(e)[:350])
# 1 profile over a switch time with sigma="estimate"
p=one(InfluentExpression(m,Q=10.,composition={"A":"1+5*step(t-t_on)"},constants={"t_on":7.}))
to=jnp.linspace(1.,15.,15); rng=np.random.default_rng(0); D=np.asarray(p.solve((0.,15.),t_eval=to,rtol=1e-9).state[:,0])+.02*rng.normal(size=15)
def pf(sig):
    r=plant_profile_likelihood(p,D[:,None],to,[K,"f.t_on"],grid=np.linspace(6.8,7.2,9),profile_param="f.t_on",observables=[("t",["A"])],sigma=sig); print("profile of t_on, sigma",sig,"ci",r.ci)
tr(lambda:pf(jnp.asarray([.02]))); tr(lambda:pf("estimate"))
# 1b adjoint trajectory params_grad for t_on
T=p.adjoint_trajectory(("t","A"),(0.,12.),[0.,12.]); print("adjoint_trajectory d/dt_on RIGHT",-.5*np.exp(-.2*5),"GOT",T.params_grad[p.parameter_index("f.t_on")])
# 2 y0 depends on parameter: start at steady state of the same k -> A stays 0.1/(0.1+k): d/dk=-0.1/(.2)^2=-2.5
p=one(m.influent({"A":1.},Q=10.)); q=p.default_parameters()
for md,df in (("rev",DifferentiationConfig()),("fwd",DifferentiationConfig(mode="forward",method="through_solve"))):
    g=lambda k:(lambda pp:p.solve((0.,5.),params=pp,y0=p.steady_state(pp).state,diff=df).state[-1,0])(q.at[p.parameter_index(K)].set(k)); print("y0(k) RIGHT -2.5 GOT",(jax.grad if md=="rev" else jax.jacfwd)(g)(.1))
# 3 dgsm bounds from FD, uniform: S <= E[g'^2](b-a)^2/pi^2/Var, A=.1/(.1+k), k in[.05,.2]
from scipy.integrate import quad
L=.15; E=lambda f:quad(f,.05,.2)[0]/L; A=lambda k:.1/(.1+k); nu=E(lambda k:(.1/(.1+k)**2)**2); V=E(lambda k:A(k)**2)-E(A)**2
print("steady dgsm RIGHT",nu*L**2/np.pi**2/V,"GOT",float(p.steady_state_dgsm([[.05,.2]],output_fn=lambda y:y[:1],wrt=[K],n_samples=64).sobol_total_bound[0,0]))
def At(k,t=5.): return .1/(.1+k)+(1-.1/(.1+k))*np.exp(-(.1+k)*t)
dA=lambda k:(At(k+1e-6)-At(k-1e-6))/2e-6; nu=E(lambda k:dA(k)**2); V=E(lambda k:At(k)**2)-E(At)**2
for md in("forward","reverse"): print("dynamic dgsm",md,"RIGHT",nu*L**2/np.pi**2/V,"GOT",float(p.dynamic_dgsm([[.05,.2]],output_fn=lambda s:s.state[-1:,0],t_span=(0.,5.),wrt=[K],n_samples=64,mode=md).sobol_total_bound[0,0]))
# elasticity incl operating
print("elasticity RIGHT",[-.5*1.0,1.],p.steady_state_sensitivity(output_fn=lambda y:y[:1],wrt=[K],operating=[{"kind":"influent_concentration","port":"f","species":"A"}],elasticity=True))
# 4 free_ic with fit, std by hand: A(t) from A0,k
y0=p.initial_state().at[0].set(2.); to=jnp.asarray([1.,2.,8.]); f=lambda k,A0:.1/(.1+k)+(A0-.1/(.1+k))*np.exp(-(.1+k)*np.asarray(to)); J=np.stack([(f(.1+1e-6,2.)-f(.1-1e-6,2.))/2e-6,(f(.1,2+1e-6)-f(.1,2-1e-6))/2e-6*2],1)/.01
r=p.calibrate(f(.1,2.)[:,None],to,[K],observables=[("t",["A"])],loss="nll",sigma=.01,laplace=True,free_ic=aquakin.FreeICConfig(["t.A"]),y0=y0.at[0].set(1.5)); print("free_ic GOT",r.params_named,r.ic_named,"std",r.params_named_std,r.ic_named_std,"RIGHT (k, A0=2 -> std/A0)",np.sqrt(np.diag(np.linalg.inv(J.T@J))))
for md in("forward","reverse"): print("fisher",plant_fisher_information(p,[("t",["A"])],to,[K],sigma=.01,y0=y0,free_ic=aquakin.FreeICConfig(["t.A"]),mode=md).std())
# 5 schedule-driven + delay
