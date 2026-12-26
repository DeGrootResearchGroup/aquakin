"""Profile over the switch time of a control law ('kla = 0.2*step(t - t_on)'), two channels, sigma='estimate'.
Law constants are plant parameters in v0.6.0 too, so this runs on both. RIGHT: A(t),B(t) in closed form
(piecewise linear ODE); grid search of the profile (N_j/2 log SSE_j) by scipy, no aquakin. ALT=1: monkeypatched fix
(count the fitted quantities). NOREF=1: #1941 without #1962's refusal."""
import sys,os; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/derivs")
from harness import *; warnings.simplefilter("ignore")
from aquakin.plant import *
from scipy.optimize import minimize_scalar
from scipy.linalg import expm
m=aquakin.load_model_from_file('/home/user/aquakin/tests/fixtures/simple_model.yaml'); K="simple_decay.A_to_B.k"
p=Plant("p",time_unit="s"); p.add_unit(CSTRUnit(name="t",model=m,volume=100.,input_port_names=["in"],conditions={"T":293.15},aeration=Aeration(species="A",kla_signal="k",do_sat=4.)))
p.add_unit(ExpressionController("c",model=m,signal_name="k",law="0.2*step(t-t_on)",constants={"t_on":7.}))
try: p.connect("t.out","c.measured")
except Exception as e: print("connect:",str(e)[:100])
p.add_influent("f",m.influent({"A":1.},Q=10.),to="t.in")
to=np.linspace(1.,15.,15)
def cf(k,t0):
    y=np.zeros(3); y[2]=1.; out=[]; tp=0.
    M=lambda kla:np.array([[-.1-k-kla,0,.1+4*kla],[k,-.1,0],[0,0,0.]])
    y0=np.r_[np.asarray(p.initial_state())[:2],1.]
    for t in to:
        z=expm(M(0.)*min(t,t0))@y0
        if t>t0: z=expm(M(.2)*(t-t0))@z
        out.append(z[:2])
    return np.array(out)
rng=np.random.default_rng(0); D=cf(.1,7.)+.02*rng.normal(size=(15,2))
s=p.solve((0.,15.),t_eval=jnp.asarray(to),rtol=1e-9); print("solve vs closed form",np.abs(np.asarray(s.state[:,:2])-cf(.1,7.)).max())
grid=np.linspace(6.6,7.4,9)
L=lambda k,t0:(7.5*np.log(((cf(k,t0)-D)**2).sum(0))).sum()
prof=np.array([minimize_scalar(lambda k:L(k,g),bounds=(.05,.2),method="bounded",options=dict(xatol=1e-9)).fun for g in grid]); prof-=prof.min()
print("RIGHT delta_loss",np.round(prof,3)); lab="GOT"
if os.environ.get("ALT"):
    import aquakin.plant.identifiability as I; o=I._threshold; I._threshold=lambda d,s,g,f,fa,n:o(d,s,g,f,None,n); lab="FIXED"
if os.environ.get("NOREF"):
    import aquakin.plant.calibrate as C; C.refuse_switch_parameters=lambda *a:None; lab="1941 only"
for sig in ("estimate",):
    try:
        r=plant_profile_likelihood(p,D,to,[K,"c.t_on"],grid=grid,profile_param="c.t_on",observables=[("t",["A","B"])],sigma=sig); print(lab,np.round(r.delta_loss,3),"ci",r.ci,"delta",getattr(r,"delta",None))
    except Exception as e: print(lab,"RAISED",type(e).__name__,str(e)[:160])
r=plant_profile_likelihood(p,D,to,[K,"c.t_on"],grid=grid,profile_param="c.t_on",observables=[("t",["A","B"])],sigma="estimate",delta=1.92); print("delta=1.92 given: ci",r.ci)
