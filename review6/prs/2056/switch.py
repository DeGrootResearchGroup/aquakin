"""Profile of a switch time (c.t_on) with sigma='estimate', a prior on t_on. argv: number of channels. Closed form by expm + SciPy."""
import sys,warnings,numpy as np,jax.numpy as jnp,aquakin
from scipy.optimize import minimize_scalar,brentq
from scipy.linalg import expm
from aquakin.plant import *
warnings.simplefilter('ignore'); print(aquakin.__file__)
m=aquakin.load_model_from_file('/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/simple_model.yaml'); K="simple_decay.A_to_B.k"
p=Plant("p",time_unit="s"); p.add_unit(CSTRUnit(name="t",model=m,volume=100.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(species="A",kla_signal="k",do_sat=4.)))
p.add_unit(ExpressionController("c",model=m,signal_name="k",law="0.2*step(t-t_on)",constants={"t_on":7.}))
p.connect("t.out","c.measured")
p.add_influent("f",m.influent({"A":1.},Q=10.),to="t.in"); to=np.linspace(1.,15.,15)
y0=np.r_[np.asarray(p.initial_state())[:2],1.]
def cf(k,t0):
    M=lambda kla:np.array([[-.1-k-kla,0,.1+4*kla],[k,-.1,0],[0,0,0.]])
    return np.array([((expm(M(.2)*(t-t0))@expm(M(0.)*t0) if t>t0 else expm(M(0.)*t))@y0)[:2] for t in to])
D=cf(.1,7.)+.02*np.random.default_rng(0).normal(size=(15,2)); grid=np.linspace(6.6,7.4,9)
for n in (1,2):
  for pr in (None,(6.8,.05)):
    L=lambda k,t0:(7.5*np.log(((cf(k,t0)-D)[:,:n]**2).sum(0))).sum()+(0 if pr is None else .5*((t0-pr[0])/pr[1])**2)
    P=lambda g:minimize_scalar(lambda k:L(k,g),bounds=(.05,.2),method="bounded",options=dict(xatol=1e-9)).fun
    dl=np.array([P(g) for g in grid]); dl-=dl.min(); print(n,'channel(s), prior',pr,'\n  RIGHT rise',np.round(dl,3))
    for delta in (None,1.92):
        try:
            r=plant_profile_likelihood(p,D[:,:n],to,[K],grid=grid,profile_param="c.t_on",observables=[("t",["A","B"][:n])],sigma="estimate",priors=None if pr is None else aquakin.PriorConfig(extra={'c.t_on':pr}),delta=delta); print('  GOT delta=',delta,np.round(r.delta_loss,3),"ci",r.ci,"threshold",r.delta)
        except Exception as e: print('  GOT delta=',delta,"RAISED",type(e).__name__,str(e)[:230])
