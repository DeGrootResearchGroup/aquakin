import warnings,numpy as np; warnings.simplefilter('ignore')
import aquakin; Y=open('mine.py').read().split("Y='''")[1].split("'''")[0]; print(aquakin.__file__); te=np.array([62.,70.,100.])
for form in ("V*[A]/(Ks+[A])","V*monod([A],Ks)","V*max([A],0)/(Ks+max([A],0))"):
  for K in (1e-9,1e-6):
    open('f.yaml','w').write(Y.format(s=.1,K=K).replace("V*[A]/(Ks+[A])",form)); m=aquakin.load_model_from_file('f.yaml')
    for lab,kw,ik in (('1e-4/1e-3',dict(rtol=1e-4,atol=1e-3),{}),('1e-4/1e-3 dtmax 1',dict(rtol=1e-4,atol=1e-3),dict(dtmax=1.)),('1e-6/1e-3',dict(rtol=1e-6,atol=1e-3),{}),('defaults',{},{})):
        try: v=np.asarray(aquakin.BatchReactor(m,m.default_conditions(),settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(**ik),**kw)).solve([0.,0.],(0.,100.),te).C)[:,0]; r=v.tolist()
        except Exception as e: r=type(e).__name__+' '+str(e)[:80]
        print(f'{form:30} Ks {K:g} {lab:18}',r,flush=True)
