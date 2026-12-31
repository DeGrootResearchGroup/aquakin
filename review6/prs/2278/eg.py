# is the washed-out state truly stable at the usual conditions? growth of 1e-3 seed in time, and full eigenvalues
exec(open("2262/ch.py").read().split('if __name__')[0]); n0=p.steady_state(params=base,y0=y0).state
idn={int(v):f"{u}.{s}" for u,d in p.named_state(jnp.arange(y0.size,dtype=float)).items() for s,v in d.items()}
s,ks,a={"n2o":("XB_AOB",(".muAOB",),.3),"bsm2":("X_ac",(".k_m_ac",),.1),"a2o":("XPAO",(".qPP",".qPHA"),.1)}[which]
q=base
for k in ks:
  for i in ix(k): q=q.at[i].multiply(a)
y=n0
for z in (q,q,q,base): r=p.steady_state(params=z,y0=y); y=r.state
sel=[i for i,n in idn.items() if n.split(".")[-1]==s]; J=np.asarray(JJ(y,base)); ev=np.linalg.eigvals(J[np.ix_(sel,sel)]).real.max(); print(which,s,"max",float(y[jnp.array(sel)].max()),"block eigenvalue",ev,"whole",np.linalg.eigvals(J).real.max())
z=np.asarray(y).copy(); z[sel]=1e-4*np.asarray(n0)[sel]; e,st,tt=bdf(z,base,300.); print("  seeded at 1e-4 of usual, after",tt,"d:",e[sel].max()/z[sel].max(),flush=True)
