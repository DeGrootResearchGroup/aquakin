"""Item 2: solves from exact zeros, both trees; saved to s_<tree>.npz. Shipped models: (a) half the species 0, (b) all zero, (c) organisms 0; plus steps, time, organisms growing from 0."""
import warnings; warnings.simplefilter('ignore'); import sys,time,numpy as np,jax,jax.numpy as jnp,aquakin; from aquakin import SolverSettings; TREE=aquakin.__file__.split('/')[-3]; out={}
M={'asm1':['XB_H','XB_A'],'asm2d':['XH','XPAO','XAUT'],'asm3':['XH','XA'],'adm1':['X_aa','X_ac','X_h2'],'precipitation_struvite_calcite':[],'precipitation_metal_phosphate_equilibrium':[],'wats_sewer':[],'asmn_n2o':['XB_AOB','XB_NOB'],'uv_h2o2':[],'ozone_bromate':[]}
for n,org in M.items():
    try: m=aquakin.load_model(n)
    except Exception as x: print(n,'LOAD',str(x)[:100]); continue
    d=np.asarray(m.default_concentrations()); p=m.default_parameters(); rng=np.random.default_rng(1); T=3. if any(s in n for s in('asm','adm')) else 1000. ; cases={'half':d*(rng.random(d.size)>.5),'zero':0*d,'def':d}
    for o in org: x=d.copy(); x[m.species_index[o]]=0.; cases['no '+o]=x
    R=aquakin.BatchReactor(m,m.default_conditions(),settings=SolverSettings(rtol=1e-6)); te=jnp.linspace(0,T,5)
    for k,x in cases.items():
        t=time.time()
        try:
            s=R.solve(jnp.asarray(x),params=p,t_span=(0.,T),t_eval=te); C=np.asarray(s.C); out[n+'|'+k]=C; st=getattr(s,'stats',None); ns=None
            for a in('num_steps','stats','n_steps'):
                q=getattr(s,a,None); ns=ns or (q.get('num_steps') if isinstance(q,dict) else q)
            g=[(o,float(np.abs(C[:,m.species_index[o]]).max())) for o in org if x[m.species_index[o]]==0]; print(f'{TREE} {n} {k}: steps {ns} {time.time()-t:.1f}s min {C.min():.2g} nan {np.isnan(C).any()} unseeded {g}',flush=True)
        except Exception as e: out[n+'|'+k]=np.array([np.nan]); print(f'{TREE} {n} {k}: FAIL {type(e).__name__} {str(e)[:90]} {time.time()-t:.1f}s',flush=True)
np.savez(f's_{TREE}.npz',**out)
