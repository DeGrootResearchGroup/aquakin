exec(open("2198/a.py").read().split('if __name__')[0])
import dataclasses
def T(tag,f):
  try: return f()
  except Exception as e: print(tag,"ERR",type(e).__name__,str(e)[:300],flush=True)
show=[("dig","X_ac"),("dig","S_ac")]
# A. the forward run's own end
p=dig(); y1=moved(p,1,.2); 
fr=p._steady_forward_frozen
import aquakin.plant.steady_solve as ss
def fwd(p,y0,**k): return fr.__func__(p,ss._steady_rhs(p,0.,p.default_parameters(),None)[0],p.default_parameters(),y0,**k)
if NEW:
  for mt in (300.,1000.,3000.):
    r=fwd(p,y1,max_time=mt); f=np.asarray(p.rhs if 0 else p.derivative(r.state)); fl=np.maximum(np.abs(np.asarray(r.state)),1e-300)
    print("forward",mt,"conv",r.converged,"residual",r.residual,"time",r.time,"X_ac",float(p.named_state(r.state)["dig"]["X_ac"]),flush=True)
    o=np.argsort(-np.abs(f)/np.maximum(np.abs(np.asarray(r.state)),1e-6))[:4]; print("   largest",[(adm.species[i],float(r.state[i]),float(f[i])) for i in o])
  w=p.run_to_steady_state(y0=y1); print("run_to_steady_state conv",w.converged,w.residual,w.time)
# B. seeded feed: acetate users in the feed
for seed in (1e-3,1e-2):
  q=dig(feed={"X_ac":seed})
  for s in (1,3,6): 
    y0=moved(q,s,.2); go(f"digester, feed X_ac {seed:g}, seed {s}",q,y0,show)
    e=q.solve((0.,2000.),y0=y0,t_eval=np.array([2000.])).state[-1]; print("     long solve X_ac",float(q.named_state(e)["dig"]["X_ac"]),flush=True)
# C. two digesters in parallel
q=dig(("dig","dig2")); sh=show+[("dig2","X_ac"),("dig2","S_ac")]
for s in range(8): 
  y0=moved(q,s,.2); r=go(f"two digesters seed {s}",q,y0,sh)
  if r is not None and s<5: e=q.solve((0.,2000.),y0=y0,t_eval=np.array([2000.])).state[-1]; n=q.named_state(e); print("     long solve X_ac",float(n["dig"]["X_ac"]),float(n["dig2"]["X_ac"]),flush=True)
