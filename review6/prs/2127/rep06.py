"""One species observed twice, saved and reopened; argv: write DIR | read DIR..."""
import sys,warnings,json,shutil,yaml,numpy as np,jax.numpy as jnp,aquakin as L
from pathlib import Path
warnings.simplefilter('ignore'); print(L.__file__)
from io import StringIO
d=Path('rep_m'); d.mkdir(exist_ok=True); (d/'m.yaml').write_text('''
model: {name: m}
species: [{name: A, units: g/m3, default_concentration: 10.0},{name: "B", units: g/m3, default_concentration: 0.0}]
parameters: {k: {value: 0.3, units: 1/d, transform: positive_log, bounds: [0.01, 5.0]}}
reactions: [{name: r, rate: "k*[A]", stoichiometry: {A: -1, B: 1}}]
''')
m=L.load_model_from_file(d/'m.yaml'); r=L.BatchReactor(m,m.default_conditions()); t=np.linspace(.5,6,8); g=np.random.default_rng(1); A=10*np.exp(-.5*t); Z=dict(A=A,B=10-A)
C=dict(AA=['A','A'],ABA=['A','B','A'],AAA=['A']*3,AB=['A','B'],A=['A'],one=['A'])
S={'AA':[.1,.6],'ABA':[.1,.4,.8],'AAA':[.1,.4,.8],'AB':[.1,.4],'A':[.1],'one':[.1]}
if sys.argv[1]=='write':
    D=Path(sys.argv[2]); shutil.rmtree(D,ignore_errors=True); D.mkdir()
    for n,o in C.items():
      for sg in ('estimate','given'):
        Y=np.c_[tuple(Z[s]+e*np.random.default_rng(i).normal(size=8) for i,(s,e) in enumerate(zip(o,S[n])))]
        f=L.calibrate(r,jnp.array([10.,0.]),Y,t,['k'],observed_species=o,loss='nll',sigma='estimate' if sg=='estimate' else np.array(S[n]),laplace=True)
        try: f.save(D/f'{n}_{sg}')
        except Exception as e: print(n,sg,'SAVE',type(e).__name__,str(e)[:200]); continue
        print('saved',n,sg,float(f.params[0]),f.sigma_estimate); continue
        try: h=L.load_calibration(D/f'{n}_{sg}')
        except Exception as e: print(n,sg,'LOAD',type(e).__name__,str(e)[:200]); continue
        eq=lambda a,b:a is None and b is None or np.array_equal(np.asarray(a),np.asarray(b))
        same=[eq(getattr(f,k),getattr(h,k)) for k in ('params','sigma_estimate','posterior_cov','loss','log_likelihood')]+[f.params_named_std==h.params_named_std,f.intervals()==h.intervals(),L.aic(f)==L.aic(h),eq(f.predictive_band(r,jnp.array([10.,0.]),t,n_draw=5).lo,h.predictive_band(r,jnp.array([10.,0.]),t,n_draw=5).lo)]
        h.save(D/f'{n}_{sg}_again'); a,b=((D/f'{n}_{sg}{x}').rglob('*') for x in ('','_again')); r2=all((D/f'{n}_{sg}_again'/p.name).read_bytes()==p.read_bytes() for p in (D/f'{n}_{sg}').iterdir())
        q=yaml.safe_load((D/f'{n}_{sg}/fit.yaml').read_text()); print(n,sg,'round trip',all(same),'resaved identical',r2,'sigma',q['sigma_estimate'],'units',q['units'].get('outputs'))
else:
    for D in sys.argv[2:]:
        for p in sorted(Path(D).iterdir()):
            try: h=L.load_calibration(p); print(D,p.name,float(h.params[0]),None if h.sigma_estimate is None else np.round(h.sigma_estimate,4),h.interval if hasattr(h,'interval') else h.intervals()['k'])
            except Exception as e: print(D,p.name,type(e).__name__,str(e)[:200])
