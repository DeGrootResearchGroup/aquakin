from common import *
import warnings
m=aquakin.load_model_from_file(B/"work/dk/models/decay.yaml"); r=aquakin.BatchReactor(m,m.default_conditions())
t=np.array([1,3,8.])*3600; Y=np.array([[7e-4,2.8e-4],[3.4e-4,5e-4],[5e-5,4.5e-4]]); K=["r.k1","r2.k2"]; C0=m.concentrations({"A":1e-3})
kw=dict(observed_species=["A","B"],loss="nll",sigma=1e-5)
q=aquakin.calibrate(r,C0,Y,t,K,laplace=True,**kw); print("fit",q.params_named["r.k1"],q.params_named_std["r.k1"])
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    for g in (np.linspace(9e-5,1.08e-4,37),np.array([5e-5,1e-4,1.5e-4,2e-4]),np.linspace(5e-5,2e-4,16),np.geomspace(1e-5,1e-3,9),np.geomspace(1e-5,1e-3,21)):
        x=aquakin.profile_likelihood(r,C0,Y,t,K,grid=g,profile_param="r.k1",**kw); print(len(g),"points; ci",x.ci,"mle",x.mle)
print("warnings",[str(x.message)[:100] for x in w])
