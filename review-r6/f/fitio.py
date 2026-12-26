import sys,warnings,numpy as np,jax.numpy as jnp,aquakin,pathlib
warnings.simplefilter("ignore")
m=aquakin.load_model_from_file("proj/old/models/dec.yaml"); r=aquakin.BatchReactor(m,aquakin.OperatingConditions())
t=np.array([.05,.1,.2,.4,.7,1,1.5,2.]); rng=np.random.default_rng(1)
A=10*np.exp(-3*t); B=30/(0.8-3)*(np.exp(-3*t)-np.exp(-.8*t)); d=np.c_[A,B]+rng.normal(0,.3,(8,2))
C0=m.concentrations({"A":10.},base="zero")
cases={"given":dict(sigma=.3),"est":dict(sigma='estimate'),"mse":dict(),"rel":dict(sigma=[.3,.6],priors=aquakin.PriorConfig()),"prior":dict(sigma=.3,priors=aquakin.PriorConfig())}
for n,k in cases.items():
    kw=dict(loss="mse" if not k else "nll",laplace=True,observed_species=["A","B"]); kw.update(k); f=pathlib.Path("fits")/n
    if sys.argv[1]=="save":
        try: res=aquakin.calibrate(r,C0,jnp.asarray(d),jnp.asarray(t),["k","k2"],**kw)
        except Exception as e: print(n,repr(e)[:200]); continue
        res.save(f)
    old=aquakin.load_calibration(f)
    print(n,"FILE",old.params_named,old.params_named_std,getattr(old,"interval_95",None),getattr(old,"sigma_estimate",None))
    if sys.argv[1]!="save":
        res=aquakin.calibrate(r,C0,jnp.asarray(d),jnp.asarray(t),["k","k2"],**kw)
        print(n,"NOW ",res.params_named,res.params_named_std,getattr(res,"interval_95",None),res.sigma_estimate)
        for a in ("aic","bic","aicc"):
            try: print("  ",a,getattr(old,a)() if callable(getattr(old,a)) else getattr(old,a),getattr(res,a)() if callable(getattr(res,a)) else getattr(res,a))
            except Exception as e: print("  ",a,repr(e)[:160])
        try: print("  post",aquakin.sample_posterior(old,n_draws=50,n_warmup=50,n_chains=2))
        except Exception as e: print("  post",repr(e)[:200])
        print("  ",str(old)[:700])
