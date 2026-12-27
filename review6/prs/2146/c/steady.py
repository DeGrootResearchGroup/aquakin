"""Constant feed: steady_state() on four clocks against a 200 d run on days; the contents of a full tank (nothing enters it) are left out, being whatever it held."""
import re
s=open("clock.py").read(); exec(s[:s.index("CS={")])
CS={"fills":dict(V=300.,out=100.,Q=(200.,200.)),"empties":dict(V=300.,out=400.,Q=(200.,200.)),"starts over full":dict(V=300.,out=100.,f0=.98),"starts near empty":dict(V=300.,out=150.,Q=(140.,140.),f0=.02),"level":dict(V=500.,level=(200.,4.,200.),Q=(260.,260.)),"level reaches full":dict(V=250.,level=(200.,2.,200.),Q=(500.,500.)),"fills, heat":dict(V=300.,out=100.,heat=True,ramp=(500.,501.)),"level, heat":dict(V=500.,level=(200.,4.,200.),Q=(260.,260.),heat=True,ramp=(500.,501.))}
for n,kw in CS.items():
    p=plant("d",**kw); r=np.asarray(p.solve((0,200.),jnp.array([200.]),rtol=1e-8).state)[-1]; o=p._state_layout["st"][0]; keep=np.ones(r.size,bool); full="level" not in kw and kw["out"]<kw.get("Q",(200.,))[0] or n=="level reaches full"
    if full: keep[o:o+a.n_species]=False
    print("==",n,"run of 200 d: level",round(float(r[o+a.n_species]),4),"temperatures",np.round(r[-2:],3) if kw.get("heat") else "",flush=True)
    for c in K:
        try: q=plant(c,**kw); z=q.steady_state(); x=np.asarray(z.state); d=np.abs(x-r)/(np.abs(r)+1e-2); print(f"   {c:4s} converged {bool(z.converged)} level {x[o+a.n_species]:.4f} largest difference from the run {d[keep].max():.1e}",np.round(x[-2:],3) if kw.get("heat") else "",flush=True)
        except Exception as e: print("  ",c,type(e).__name__,str(e)[:200].replace("\n"," "))
p=None
print("== heat, in time, on clocks"); ref=None
for c in K:
    q=plant(c,V=300.,out=100.,Q=(200.,350.),heat=True); x=np.asarray(q.solve((0,3.*K[c]),jnp.array([.7,1.2,3.])*K[c],rtol=1e-8).state); ref=x if ref is None else ref; print("  ",c,"temperatures",np.round(x[:,-2:],4).tolist(),"against days %.1e"%np.abs((x-ref)/(np.abs(ref)+1e-2)).max(),flush=True)
