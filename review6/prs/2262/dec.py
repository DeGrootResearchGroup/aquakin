# decide single cases of l.py by a solve in time: which index list, how long
idx=[int(x) for x in __import__("sys").argv[4].split(",")]
exec(open("2262/l.py").read().split("f=np.asarray(p.derivative")[0]); a,b=[pickle.load(open(f"2262/l_{which}_{t}.pkl","rb")) for t in ("b2262","p2262")]
T0=float(sys.argv[3])
def nm(x):
  n=p.named_state(jnp.asarray(x)); u="tank5" if "tank5" in n else "aer3"; return {k:float(f"{float(v):.4g}") for k,v in n[u].items() if k in("XB_H","XB_AOB","XB_NOB","SNH","XPAO","XAUT","XH","SNH4","SO","SO2")}
for i in idx:
  A,B=a[i],b[i]; print(f"-- {which} {i}: main conv {A[0]} its {A[1]} | new conv {B[0]} its {B[1]} res {B[4]:.1e}\n   main",nm(A[3]),"\n   new ",nm(B[3]),flush=True); y=jnp.asarray(B[6]); t=0; s0=time.time()
  try:
    for k in range(1,6):
      s=p.solve((0.,T0/5),t_eval=jnp.array([T0/5]),y0=y,params=jnp.asarray(B[5]),integrator=aquakin.IntegratorConfig(max_steps=20000)); y=s.state[-1]; print(f"   time {k*T0/5:g}",nm(y),f"{time.time()-s0:.0f}s",flush=True)
    d=lambda x:float(np.max(np.abs(np.asarray(x)-np.asarray(y))/(np.abs(np.asarray(y))+1e-5*np.abs(np.asarray(y)).max()))); print(f"   off: main {d(A[3]):.2g} new {d(B[3]):.2g}",flush=True)
  except Exception as e: print("   time:",str(e)[:120],f"{time.time()-s0:.0f}s",flush=True)
