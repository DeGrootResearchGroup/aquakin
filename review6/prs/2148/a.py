import warnings,sys,time,os,tempfile,numpy as np,jax,jax.numpy as jnp,aquakin
warnings.simplefilter("ignore"); D=tempfile.mkdtemp()
# fast reversible reactions: round-off of large cancelling rates
Y="""
model: {{name: eq{n}, version: "1.0", description: "fast equilibrium with a slow drain"}}
clip_negative_states: {clip}
species:
  - {{name: A, description: a, units: g/m3, default_concentration: 10.0}}
  - {{name: B, description: b, units: g/m3, default_concentration: 0.0}}
  - {{name: P, description: p, units: g/m3, default_concentration: 0.0}}
conditions:
  - {{name: T, description: temperature, units: K, default: 293.15}}
reactions:
  - {{name: fwd, description: f, rate: "kf*[A]", parameters: {{kf: {{value: {kf}, units: 1/d}}}}, stoichiometry: {{A: -1, B: 1}}}}
  - {{name: bwd, description: b, rate: "kb*[B]", parameters: {{kb: {{value: {kb}, units: 1/d}}}}, stoichiometry: {{A: 1, B: -1}}}}
  - {{name: drain, description: d, rate: "k*[B]", parameters: {{k: {{value: 0.1, units: 1/d}}}}, stoichiometry: {{B: -1, P: 1}}}}
"""
def mk(kf,kb,clip="true"):
  f=D+f"/m{kf:g}_{kb:g}_{clip}.yaml"; open(f,"w").write(Y.format(n="x",kf=f"{kf:e}",kb=f"{kb:e}",clip=clip)); return aquakin.load_model_from_file(f)
def nst(s): 
  st=getattr(s,"stats",None); 
  return {k:int(v) for k,v in st.items() if "step" in k and np.ndim(v)==0} if isinstance(st,dict) else st
for kf in (1e4,1e6,1e8,1e10,1e12,1e14):
  for rb in (1.,1e-3,1e3):
    m=mk(kf,kf*rb)
    for rt,at in ((None,None),(1e-4,1e-3),(1e-8,1e-10),(1e-10,1e-12)):
      kw={} if rt is None else dict(rtol=rt,atol=at)
      for order in (3,5):
        R=aquakin.BatchReactor(m,m.default_conditions(),settings=aquakin.SolverSettings(integrator=aquakin.IntegratorConfig(order=order),**kw))
        t0=time.time()
        try: s=R.solve(m.default_concentrations(),(0.,30.),np.array([10.,30.])); C=np.asarray(s.C)
        except Exception as e: print(f"kf {kf:g} ratio {rb:g} rtol {rt} order {order} RAISES {type(e).__name__} {str(e)[:90]}",flush=True); continue
        x=0.1/(1+rb); right=10*np.exp(-x*np.array([10.,30.])); print(f"kf {kf:g} ratio {rb:g} rtol {rt} order {order} err {np.max(np.abs(C[:,0]+C[:,1]-right))/10:.1e} {nst(s)}",flush=True)
