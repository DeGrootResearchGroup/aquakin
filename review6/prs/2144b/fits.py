"""Fits with the option off and on: same optimum, spread, Fisher information, posterior; against the closed form."""
import sys,warnings,time; warnings.simplefilter("ignore"); sys.path.insert(0,"../2123")
import aquakin,jax,jax.numpy as jnp,numpy as np
from aquakin import *; from aquakin.plant import plant_profile_likelihood,plant_fisher_information
import battery as Q
print(aquakin.__file__); I=IntegratorConfig; ON=I(reuse_jacobian=True)
def T(l,f):
    t=time.time()
    try: r=f(); print(f"{l:44s} {r}  {time.time()-t:.0f}s",flush=True); return r
    except Exception as e: print(l,"RAISED",type(e).__name__,str(e)[:300].replace("\n"," "),flush=True)
s=aquakin.load_model_from_file('/tmp/claude-0/s/258095737608/scratchpad/pr/p2144/tests/fixtures/simple_model.yaml'); K="A_to_B.k"; t=np.linspace(1,12,12); D=(np.exp(-.1*t)+.03*np.random.default_rng(1).normal(size=12))[:,None]
g=np.linspace(.05,.2,200001); L=np.array([((np.exp(-g[i:i+1000,None]*t)-D[:,0])**2).sum(1) for i in range(0,200001,1000)],dtype=object); L=np.concatenate(L).astype(float)
print("closed form optimum",g[L.argmin()],"sd",1/np.sqrt((L[L.argmin()+500]+L[L.argmin()-500]-2*L.min())/(500*(g[1]-g[0]))**2/2/.03**2))
R={n:BatchReactor(s,s.default_conditions(),settings=SolverSettings(rtol=1e-8,integrator=i)) for n,i in (("off",I()),("ON",ON))}
for n,r in R.items():
    f=T(n+" reactor calibrate",lambda:(lambda f:(R.__setitem__("f"+n,f),f.params_named,f.params_named_std,f.converged)[1:])(aquakin.calibrate(r,[1.,0.],D,t,[K],observed_species=["A"],loss="nll",sigma=.03,transforms={K:"none"},laplace=True)))
    T(n+" fisher std",lambda:np.asarray(aquakin.fisher_information(r,Experiment(jnp.array([1.,0.]),t,sigma=.03,observed_species=["A"]),[K],params=R["f"+n].params).std()) if not isinstance(R["f"+n],BatchReactor) else 0)
    T(n+" posterior",lambda:(lambda q:(np.quantile(q.params_named[K],[.05,.5,.95]),q.r_hat))(aquakin.sample_posterior(R["f"+n],r,config=SamplerConfig(n_draws=500,n_warmup=300))))
    T(n+" profile",lambda:aquakin.profile_likelihood(r,[1.,0.],D,t,[K],grid=np.linspace(.08,.12,9),profile_param=K,observed_species=["A"],sigma=.03).ci)
p,_,_,_,_=Q.C["several"](); v=p.default_parameters(); names=["asm1.muA","asm1.muH"]; ix=[p.parameter_index(k) for k in names]; tt=np.linspace(6,9,7); tr=v.at[ix[0]].multiply(1.15).at[ix[1]].multiply(.9); ob=np.asarray(p.solve((0,9.),tt,params=tr,rtol=1e-9).C_named("t3","SNH"))
for n,i in (("off",I()),("ON",ON)):
    T(n+" Plant.calibrate, fitted/true",lambda:(lambda f:(np.asarray(f.params)[ix]/np.asarray(tr)[ix],f.loss,f.converged,f.n_iter))(p.calibrate(ob,tt,names,target="t3",observed_channels=["SNH"],t_span=(0,9.),integrator=i)))
