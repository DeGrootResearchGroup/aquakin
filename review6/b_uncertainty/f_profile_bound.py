"""sigma='estimate', two outputs, the profiled parameter's best value on its bound: the threshold falls back to N - p over every output."""
from common import *
m=load(LINEAR); r=reactor(m); C0=np.zeros(2); rng=np.random.default_rng(4)
t=np.linspace(.2,4,40); Y=np.full((40,2),np.nan)
i=[9,19,29,39]; Y[i,0]=1.*t[i]+0.3*rng.standard_normal(4)     # a + b = 1 in truth 4 points; b (Y2) 40 points
Y[:,1]=1.*t+.02*rng.standard_normal(40)
for lo in (1e-3,None):
    kw=dict(loss="nll",sigma="estimate",transforms={"a":"none","b":"none"},optimizer=aquakin.OptimizerConfig(method="gauss_newton",tol=1e-11,bounds={"a":(lo,None)} if lo else None))
    f,w=quiet(aquakin.calibrate,r,C0,Y,t,["a","b"],initial_params=jnp.array([.5,1.,1.]),laplace=aquakin.LaplaceConfig(method="gauss_newton"),**kw)
    g=np.linspace(1e-3,1.2,30) if lo else np.linspace(-1.3,1.2,50)
    p,w=quiet(aquakin.profile_likelihood,r,C0,Y,t,["a","b"],initial_params=jnp.array([.5,1.,1.]),grid=g,profile_param="a",**kw)
    print("lower bound",lo,"at_bound",f.at_bound,f.params_named,f.degrees_of_freedom,"delta",p.delta,"ci",p.ci,w)
nu=3;print("right delta for 4 points, 1 fitted:",4/2*np.log1p(stats.t.ppf(.975,3)**2/3))
