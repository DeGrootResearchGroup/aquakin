from loops import *
def steady(p,names,y0=None,label="",operating=None):
    p0=p.default_parameters()
    def sol(q,**k): 
        s=p.steady_state(q,y0=y0,tol=1e-10,**k); return s
    s=sol(p0); y=np.asarray(s.state)
    print(label,"converged",s.converged,"resid",s.residual)
    sc=1/np.maximum(np.abs(y),1e-9); sc=np.where(np.abs(y)>1e-9,sc,0)
    R={}
    for md in("forward","reverse"):
        try: R[md]=np.asarray(p.steady_state_sensitivity(p0,state=s.state,wrt=names,mode=md,operating=operating))
        except Exception as e: print("  ",md,type(e).__name__,str(e)[:200])
    ix=jnp.asarray([p.parameter_index(n) for n in names])
    for nm,J in(("jacfwd",jax.jacfwd),("jacrev",jax.jacrev)):
        try: R[nm]=np.asarray(J(lambda th: p.steady_state(p0.at[ix].set(th),y0=s.state,tol=1e-10).state)(p0[ix]))
        except Exception as e: print("  ",nm,type(e).__name__,str(e)[:200])
    allf=[]
    for j,n in enumerate(names):
        i=p.parameter_index(n); v=float(p0[i]); d=1e-4*(abs(v) or 1)
        allf.append((n,v or 1,(np.asarray(sol(p0.at[i].add(d)).state)-np.asarray(sol(p0.at[i].add(-d)).state))/2/d))
    for o in operating or []:
        k={"influent_flow":"Q_scale"}.get(o["kind"],"C_scale")
        def des(z):
            if k=="Q_scale": return {"influent":{o["port"]:{k:z}}}
            mm=p.influents[o["port"]].model; c=np.ones(mm.n_species); c[mm.species_index[o["species"]]]=z; return {"influent":{o["port"]:{k:jnp.asarray(c)}}}
        a,b=[np.asarray(sol(p0,design=des(1+z)).state) for z in(1e-4,-1e-4)]
        allf.append((str(o),1,(a-b)/2e-4))
    for j,(n,v,fd) in enumerate(allf):
        den=max(np.linalg.norm(fd*sc*v),1e-9); line=f"   {n:40s} {den:9.2e}"; bad=False
        for r,S in R.items():
            if j>=S.shape[1]: continue
            e=np.linalg.norm((S[:,j]-fd)*sc*v)/max(den,1e-6); line+=f" {r}={e:8.1e}"; bad|= not e<1e-3
        print(line+(" <<<<" if bad else ""),flush=True)
if __name__=="__main__":
    for k in (sys.argv[1:] or P):
        try:
            p,to=P[k]()
            p.add_influent("feed",InfluentSeries.constant(m,Q=10.,A=1.,B=.2),to=to)
            steady(p,[n for n in p.parameter_names() if not n.endswith(".T")],label=k,operating=[{"kind":"influent_flow","port":"feed"},{"kind":"influent_concentration","port":"feed","species":"A"}])
        except Exception as e:
            import traceback; print(k,"FAILED",type(e).__name__,str(e)[:300]); traceback.print_exc(limit=-2)
