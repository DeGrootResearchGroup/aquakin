exec(open("2148/b.py").read().split("r=np.random")[0])
M=sorted(f[:-5] for f in os.listdir(os.path.dirname(aquakin.__file__)+"/models") if f.endswith(".yaml"))
if len(sys.argv)>2: M=[x for i,x in enumerate(M) if i%int(sys.argv[2])==int(sys.argv[1])]
for n in M:
  m=aquakin.load_model(n); unit=getattr(m,"time_unit",None); T={"s":3600.,"min":600.,"h":240.,"d":20.}.get(unit,20.); r=np.random.default_rng(7)
  cs={k:aquakin.BatchReactor(m,m.default_conditions(),settings=aquakin.SolverSettings(**k2)) for k,k2 in (("def",{}),("loose",dict(rtol=1e-4,atol=1e-3 if unit=="d" else None) if unit=="d" else dict(rtol=1e-4)),("o3",dict(integrator=aquakin.IntegratorConfig(order=3))),("ref",dict(rtol=1e-9)))}
  for i in range(5):
    y=np.asarray(m.default_concentrations())*(1 if i==0 else 10**r.uniform(-2,1,len(m.species))); y=np.where(r.random(len(y))<(.2 if i>1 else 0),0,y); t=np.linspace(0,T,7)
    out={}
    for k,R in cs.items():
      N[:]=[0,0]
      try: C=np.asarray(R.solve(y,(0.,T),t).C); jax.effects_barrier(); out[k]=(C,list(N))
      except Exception as e: out[k]=(None,type(e).__name__)
    ref=out["ref"][0]
    def e(k):
      C=out[k][0]
      if C is None: return out[k][1]
      return f"{np.max(np.abs(C-ref)/(np.max(np.abs(ref),0)+1e-3*np.max(np.abs(ref)))):.0e}/{out[k][1][0]}+{out[k][1][1]}" if ref is not None else f"?/{out[k][1][0]}"
    print(n,unit,i,{k:e(k) for k in ("def","loose","o3")},"ref",out["ref"][1],flush=True)
