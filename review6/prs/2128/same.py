import aquakin,numpy as np,sys,warnings
from aquakin import *
warnings.simplefilter("ignore"); F='/tmp/claude-0/s/258095737608/scratchpad/pr/main/tests/fixtures/'; o={}
m=aquakin.load_model_from_file(F+'simple_model.yaml'); r=aquakin.BatchReactor(m,m.default_conditions()); T=np.linspace(1,12,12); D=(np.exp(-.1*T)+.05*np.random.default_rng(1).normal(size=12))[:,None]
fit=lambda tr,ps=None,pr=None,sig=.05,b=None:aquakin.calibrate(r,[1.,0.],D,T,["A_to_B.k"],observed_species=["A"],loss="nll",sigma=sig,transforms={"A_to_B.k":tr},laplace=LaplaceConfig(include_ic=ps is not None),free_ic=ps,priors=pr,optimizer=OptimizerConfig(bounds=b))
cs=dict(a=fit("none"),b=fit("positive_log",FreeICConfig(["A"],bounds=(.5,2.))),c=fit("positive_log",FreeICConfig(["A","B"],bounds=(1e-3,2.),prior_log_std=.3),PriorConfig(extra={"A_to_B.k":(.12,.02)}),"estimate"),d=fit("positive_log",b={"A_to_B.k":(.05,.3)}))
z=aquakin.load_model_from_file(F+'zero_order_pair.yaml'); rz=aquakin.BatchReactor(z,z.default_conditions()); t=np.array([1.,2,3,4])
for n,f in cs.items():
    for s in (0,7): o[n+str(s)]=sample_posterior(f,r,config=SamplerConfig(seed=s,n_draws=300,n_warmup=200),prior_space="physical" if s else "transformed").chains
    o[n+"pd"]=f.posterior_draws(m,50,seed=3); o[n+"b"]=f.at_bound
np.save(sys.argv[1],o,allow_pickle=True)
