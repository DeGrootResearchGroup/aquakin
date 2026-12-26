"""Band of a fit whose times are in u, on models with rates per s, d, h, min. RIGHT = analytic."""
import warnings,tempfile,sys,shutil,numpy as np,aquakin,jax.numpy as jnp
from pathlib import Path
warnings.simplefilter('ignore'); print(aquakin.__file__); d=Path(tempfile.mkdtemp())
S={'s':1.,'min':60.,'h':3600.,'d':86400.}
def model(mu):
    f=d/f'm{mu}.yaml'; k=2/S['d']*S[mu]  # 2 per day
    f.write_text(f"model: {{name: m}}\nspecies: [{{name: A, units: g/m3, default_concentration: 10.0}}]\nparameters: {{k: {{value: {k}, units: 1/{mu}, transform: positive_log, bounds: [{k/100}, {k*100}]}}}}\nreactions: [{{name: r, rate: \"k*[A]\", stoichiometry: {{A: -1}}}}]\n")
    return aquakin.load_model_from_file(f)
save=Path(sys.argv[1]) if len(sys.argv)>1 else None
if save: shutil.rmtree(save,ignore_errors=True); save.mkdir()
days=np.array([.1,.3,.6,1.]); C0=jnp.array([10.]); rng=np.random.default_rng(0); noise=rng.normal(0,.02,(4,1))
for mu in S:
    m=model(mu); r=aquakin.BatchReactor(m,m.default_conditions())
    for u in (None,*S):
        U=u or mu; t=days*S['d']/S[U]; y=10*np.exp(-2*days)[:,None]+noise
        kw={} if u is None else {'time_unit':u}
        f=aquakin.calibrate(r,C0,y,t,['k'],loss='nll',sigma=.02,laplace=True,**kw)
        kd=float(f.params[0])*S['d']/S[mu]; want=10*np.exp(-kd*days)
        out=[]
        fs=[f]
        p=(save or d)/f'fit_{mu}_{u}'; shutil.rmtree(p,ignore_errors=True); f.save(p); fs.append(aquakin.load_calibration(p))
        for g in fs:
            b=g.predictive_band(r,C0,t,n_draw=9); out.append(np.max(np.abs(b.median[:,0]/want-1))); assert np.array_equal(b.t,t)
        lb=f.predictive_band(r,C0,list(t),draws=np.asarray(f.params)[None]).median[:,0]
        print(f'model {mu:3} fit {u!s:4} k/d={kd:.5f} max rel err band: fit {out[0]:.1e} loaded {out[1]:.1e} own params {np.max(np.abs(lb/want-1)):.1e} raw',repr(float(b.median[1,0])),'<<<' if max(out)>2e-3 else '')
