"""One batch: supply 1 + s*max(t-t0,0) per day, uptake 2*A/(Ks+A). A stays near 0 until the supply passes 2, then A = s/2*(t-ts)^2, ts = t0 + 1/s.
RIGHT: that closed form (Ks negligible), and SciPy Radau at rtol 1e-10."""
import warnings,sys,numpy as np,jax.numpy as jnp; warnings.simplefilter('ignore')
import aquakin; print(aquakin.__file__)
from scipy.integrate import solve_ivp
Y='''model: {{name: su, version: "1.0", description: x, references: []}}
species:
  - {{name: A, description: a, units: g/m3, default_concentration: 0.0}}
  - {{name: C, description: clock, units: d, default_concentration: 0.0}}
conditions:
  - {{name: T, description: t, units: K, default: 293.15}}
reactions:
  - {{name: supply, description: d, rate: "k0*(1 + s*max([C]-50,0))", parameters: {{k0: {{value: 1.0, units: g/m3/d}}, s: {{value: {s}, units: 1/d}}}}, stoichiometry: {{A: 1}}}}
  - {{name: tick, description: d, rate: "one", parameters: {{one: {{value: 1.0, units: "-"}}}}, stoichiometry: {{C: 1}}}}
  - {{name: uptake, description: d, rate: "V*[A]/(Ks+[A])", parameters: {{V: {{value: 2.0, units: g/m3/d}}, Ks: {{value: {K}, units: g/m3}}}}, stoichiometry: {{A: -1}}}}
'''
IC=getattr(aquakin,'IntegratorConfig')
for K,s,T,rt,at in ((1e-11,.5,60.,1e-4,None),(1e-13,.1,100.,1e-4,1e-3),(1e-9,.1,100.,1e-4,1e-3),(1e-6,.1,100.,1e-4,1e-3),(1e-13,.1,100.,1e-6,1e-6),(1e-13,.1,100.,1e-4,None)):
    y=Y.format(s=s,K=K); open('m.yaml','w').write(y)
    try: m=aquakin.load_model_from_file('m.yaml')
    except Exception as e: print(type(e).__name__,str(e)[:300]); break
    ts=50+1/s; te=np.array([ts+.5,ts+1,ts+2,T]); right=s/2*(te-ts)**2
    q=solve_ivp(lambda t,A:[1+s*max(t-50,0)-2*max(A[0],0)/(K+max(A[0],0))],(0,T),[0.],method='Radau',rtol=1e-10,atol=1e-14,t_eval=te,max_step=.05) if K>=1e-9 else None
    out={}
    for n,kw in (('default',{}),('reuse',dict(reuse_jacobian=True))):
        try:
            c=IC(**kw); kk={} if at is None else dict(atol=at); r=aquakin.BatchReactor(m,m.default_conditions(),settings=aquakin.SolverSettings(rtol=rt,integrator=c,**kk))
            out[n]=np.round(np.asarray(r.solve([0.,0.],(0.,T),te).C)[:,0],4).tolist()
        except TypeError as e: out[n]=str(e)[:90]
        except Exception as e: out[n]=type(e).__name__+str(e)[:120]
    print(f'Ks {K:g} slope {s} rtol {rt:g} atol {at}: RIGHT',np.round(right,4).tolist(),'SciPy',None if q is None else np.round(q.y[0],4).tolist()); [print('     ',n,v) for n,v in out.items()]
