# optimize_experiment on A->B->C against a grid search on a Fisher matrix written by hand
import aquakin, numpy as np, time, sys, itertools
from pathlib import Path
print(aquakin.__file__)
m=aquakin.load_model_from_file(str(Path(__file__).parent/"chain.yaml"))
r=aquakin.BatchReactor(m,m.default_conditions()); C0=m.default_concentrations()
k1,k2,A0=1.0,.1,10.
def sens(t):  # dB/dk1, dB/dk2 ; sigma 0.1
    t=np.asarray(t,float); d=k2-k1; g=np.exp(-k1*t)-np.exp(-k2*t); B=A0*k1/d*g
    d1=A0*g*(1/d+k1/d**2)+A0*k1/d*(-t*np.exp(-k1*t)); d2=-A0*k1/d**2*g+A0*k1/d*(t*np.exp(-k2*t))
    return np.stack([d1,d2],-1)/.1
def crit(t,c):
    J=sens(t); F=np.einsum('...ni,...nj->...ij',J,J); det=np.linalg.det(F); w=np.linalg.eigvalsh(F)
    with np.errstate(all='ignore'):
        return {"D":np.log(np.maximum(det,1e-300)),"A":-(F[...,0,0]+F[...,1,1])/np.maximum(det,1e-300),"E":w[...,0],"modified_E":-w[...,1]/np.maximum(w[...,0],1e-300)}[c]
def brute(n,lo,hi,gap,c):
    g=np.linspace(lo,hi,{2:400,3:140}[n]); I=np.array(list(itertools.combinations(range(len(g)),n))); T=g[I]
    T=T[np.all(np.diff(T,axis=1)>=gap-1e-9,axis=1)]; v=crit(T,c); b=T[np.argmax(v)]
    from scipy.optimize import minimize
    q=minimize(lambda x:-crit(np.sort(x),c) if (np.diff(np.sort(x)).min()>=gap-1e-12 and x.min()>=lo and x.max()<=hi) else 1e12,b,method="Nelder-Mead",options=dict(xatol=1e-7,fatol=1e-10,maxiter=4000))
    return max(-q.fun,v.max()),np.sort(q.x)
rng=np.random.default_rng(3); obs=aquakin.Experiment(C0,np.array([1.,5.]),sigma=.1,observed_species=["B"])
free=["r1.k1","r2.k2"]; tr={"r1.k1":"none","r2.k2":"none"}
sgn={"D":1,"E":1,"A":-1,"modified_E":-1}
from dataclasses import replace
nst=int(sys.argv[1])
for n,lo,hi,gap in [(3,0.,30.,2.),(3,2.,200.,5.),(3,0.,2000.,1.)]:
  for c in ["A","E","modified_E"]:
    bv,bt=brute(n,lo,min(hi,100.),gap,c); hit=worse=bad=0; t0=time.time(); vals=[]; errs=0;dis=0
    for s in range(nst):
        rs=np.random.default_rng(s)
        while 1:
            t=np.sort(rs.uniform(lo,min(hi,60.),n))
            if np.diff(t).min()>=max(gap,1e-2):break
        try: q=aquakin.optimize_experiment(r,replace(obs,t_obs=t),free,criterion=c,transforms=tr,time_bounds=(lo,hi),min_spacing=gap)
        except Exception as e: errs+=1; vals.append(np.nan); continue
        T=np.asarray(q.experiments[0].t_obs); v=q.value*sgn[c]; own=crit(T,c); 
        if abs(own-v)>1e-3*max(1,abs(v)): dis+=1
        if np.diff(T).min()<gap*(1-1e-6) or T[-1]>hi*(1+1e-9) or T[0]<lo: bad+=1
        if v<q.initial_value*sgn[c]-1e-6*abs(q.initial_value): worse+=1
        vals.append(v); hit+= v>=bv-(0.01 if c=="D" else .01*abs(bv))
    np.save(f"p_{sys.argv[2]}_{lo}_{hi}_{c}.npy",np.r_[bv,vals])
    print(f"n={n} win=({lo},{hi}) gap={gap} {c:10} brute {bv:.6g} at {np.round(bt,2)}: hit {hit}/{nst} worse_than_start {worse} infeasible {bad} err {errs} disagree {dis} | {hit} {time.time()-t0:.0f}s",flush=True)
