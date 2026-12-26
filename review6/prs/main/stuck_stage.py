"""Uptake with A held at 0 below 0. RIGHT s/2 (t-ts)^2, ts = 50 + 1/s. Default and reuse_jacobian."""
import warnings,numpy as np; warnings.simplefilter('ignore')
import aquakin; Y=open('mine.py').read().split("Y='''")[1].split("'''")[0]; print(aquakin.__file__)
hasr='reuse_jacobian' in aquakin.IntegratorConfig.__dataclass_fields__
for K,s,rt,at in ((1e-11,.5,1e-4,None),(1e-13,.5,1e-4,None),(1e-6,.1,1e-4,1e-3),(1e-9,.1,1e-4,1e-3),(1e-13,.1,1e-4,1e-3),(1e-13,.1,1e-4,None),(1e-13,.1,1e-6,None)):
    open('g.yaml','w').write(Y.format(s=s,K=K).replace("V*[A]/(Ks+[A])","V*max([A],0)/(Ks+max([A],0))")); m=aquakin.load_model_from_file('g.yaml'); ts=50+1/s; te=np.array([ts+1,ts+2,ts+8,100.])
    print(f'Ks {K:g} slope {s} rtol {rt:g} atol {at} RIGHT',np.round(s/2*(te-ts)**2,3).tolist())
    for r in (False,True)[:1+hasr]:
        kw={} if at is None else dict(atol=at); ik=dict(reuse_jacobian=True) if r else {}
        try: v=np.round(np.asarray(aquakin.BatchReactor(m,m.default_conditions(),settings=aquakin.SolverSettings(rtol=rt,integrator=aquakin.IntegratorConfig(**ik),**kw)).solve([1.,0.],(0.,100.),te).C)[:,0],3).tolist()
        except Exception as e: v=type(e).__name__+' '+str(e)[:90]
        print('    ','reuse  ' if r else 'default',v,flush=True)
