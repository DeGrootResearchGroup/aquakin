exec(open("2262/ch.py").read().split('if __name__')[0]); n0=p.steady_state(params=base,y0=y0).state
idn={int(v):f"{u}.{s}" for u,d in p.named_state(jnp.arange(y0.size,dtype=float)).items() for s,v in d.items()}
def amt(y,s): return max(float(y[i]) for i,n in idn.items() if n.split(".")[-1]==s)
cs={"a2o":[("XPAO",(".qPP",".qPHA"),.1),("XPAO",(".bPAO",),8.),("XAUT",(".muAUT",),.3)],"n2o":[("XB_AOB",(".muAOB",),.3),("XB_NOB",(".muNOB",),.3)],"bsm2":[("XB_A",(".muA",),.3),("X_pro",(".k_m_pro",),.1),("X_ac",(".k_m_ac",),.1),("X_h2",(".k_m_h2",),.05)]}[which]
for s,ks,a in cs:
  for n in (1,4):
    q=base
    for k in ks:
      assert ix(k),k
      for i in ix(k): q=q.at[i].multiply(a)
    y=n0; o=["%.1e"%amt(y,s)]
    for j in range(n+1):
      z=q if j<n else base; prev=y; t=time.time(); r=p.steady_state(params=z,y0=y); y=r.state; o.append("%.1e%s"%(amt(y,s),"" if r.converged else "(nc)"))
    e,st,tt=bdf(n0 if False else prev,base); print(which,s,ks,"x",a,"times",n,"|",o,r.method,"last res %.1e"%float(r.residual),"off healthy %.1e"%D(y,n0),"off in-time %.1e"%D(y,e),st,round(tt),"%.1e"%amt(e,s),f"{time.time()-t:.0f}s",flush=True)
