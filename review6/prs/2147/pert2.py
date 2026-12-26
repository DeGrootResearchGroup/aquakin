"""Other designs on the ozone model against a grid of my own (SciPy sensitivities): windows not from 0, base runs, a fitted starting pool, A / E / modified_E.
usage: pert2.py <n starts> <cases>  Starts are drawn at random (not only disturbed). Saves values for a comparison of two trees."""
import sys,time,warnings,aquakin,numpy as np
from scipy.integrate import solve_ivp
from ref import rhs
warnings.simplefilter("ignore"); print(aquakin.__file__); tree=aquakin.__file__.split("/")[-3]
def sens(dose,t,pool):
    "columns: log k1, log k2 (, log D0)"
    def f(t_,y,k1=.01,k2=2e-6):
        O,D,M=y[:3]; g=rhs(t_,y[:9],k1,k2); o,d,m=y[9:]; da=k1*(o*D+O*d); db=k2*(o*M+O*m); return [*g,-da-db,-da,-db]
    u,inv=np.unique(t,return_inverse=True); s=solve_ivp(f,(0,max(u[-1],1e-9)*(1+1e-12)),[dose,15.,1000.]+[0]*7+[15.,0],method="LSODA",rtol=1e-10,atol=1e-10,t_eval=u)
    return s.y[[3,6,9] if pool else [3,6]].T[inv]
def crit(F,c):   # larger is better
    w=np.linalg.eigvalsh(F); w0=np.maximum(w[...,0],1e-300)
    return {"D":np.log(np.maximum(w,1e-300)).sum(-1),"E":w[...,0],"A":-(1/np.maximum(w,1e-300)).sum(-1),"modified_E":-w[...,-1]/w0}[c]
B=[10.,300.]
#      window        n  gap  crit         base pool dose bounds
CS={"base_E":((0.,3600.),3,10.,"E",1,0,(20.,150.)),"late_D":((60.,3600.),5,20.,"D",0,0,(20.,150.)),"late1_D":((5.,900.),4,5.,"D",0,0,(20.,150.)),"base_D":((0.,3600.),3,10.,"D",1,0,(20.,150.)),"pool_D":((0.,3600.),6,5.,"D",0,1,(20.,150.)),"pool_E":((1.,1800.),6,5.,"E",0,1,(20.,150.)),
"A0":((0.,3600.),4,10.,"A",0,0,(20.,150.)),"A1":((1.,1800.),6,5.,"A",0,0,(20.,150.)),"E0":((0.,3600.),4,10.,"E",0,0,(20.,150.)),"modE0":((0.,3600.),4,10.,"modified_E",0,0,None),"modE1":((1.,1800.),5,5.,"modified_E",0,0,None),"nodose_D":((0.,7200.),6,10.,"D",0,0,None),"base_A":((0.,3600.),3,10.,"A",1,0,(20.,150.)),"one_base":((0.,3600.),1,0.,"D",1,0,None)}
m=aquakin.load_model_from_file("/tmp/claude-0/s/258095737608/scratchpad/pr/main/examples/ozone_demand.yaml"); r=aquakin.BatchReactor(m,m.default_conditions()); FP=["fast.k1","slow.k2"]
def F0(base,pool):
    if not base: return 0.
    S=sens(50.,np.array(B),pool); return S.T@S
def grid(win,n,gap,c,base,pool,db):
    tg=np.unique(np.r_[win[0]+np.geomspace(1e-2,win[1]-win[0],350),np.linspace(win[0],min(win[1],1500),300),win[0]]); best=(-1e300,); rng=np.random.default_rng(1); f0=F0(base,pool)
    for dose in (np.arange(20,151,10.) if db else [50.]):
        S=sens(dose,tg,pool); P=S[:,:,None]*S[:,None,:]; itp=lambda q:(lambda s:s[...,:,None]*s[...,None,:])(np.stack([np.interp(q,tg,S[:,i]) for i in range(S.shape[1])],-1))
        for _ in range(10):
            t=np.sort(np.clip(np.exp(rng.uniform(0,np.log(min(win[1],3000)),n)),*win))
            for i in range(1,n): t[i]=max(t[i],t[i-1]+gap)
            if t[-1]>win[1]: continue
            v=crit(itp(t).sum(0)+f0,c)
            for _ in range(40):
                v0=v
                for i in range(n):
                    for j in range(i+1,n+1):
                        lo=(t[i-1]+gap if i else win[0])-t[i]; hi=(t[j]-gap if j<n else win[1])-t[j-1]; cand=tg-t[i]; cand=np.r_[cand[(cand>=lo)&(cand<=hi)],lo,hi]
                        q=np.repeat(t[None],len(cand),0); q[:,i:j]+=cand[:,None]; w=crit(itp(q).sum(1)+f0,c); k=w.argmax()
                        if w[k]>v+1e-12*abs(v): v=w[k]; t=q[k]
                if v-v0<1e-7*abs(v0): break
            if v>best[0]: best=(v,dose,t.copy())
    return best
def score(t,dose,c,base,pool): S=sens(dose,np.asarray(t,float),pool); return float(crit(S.T@S+F0(base,pool),c))
def gain(t,dose,win,gap,c,base,pool,db):
    v=score(t,dose,c,base,pool); g=0.; n=len(t)
    for h in (1e-3,1e-2):
        for s in (-1,1):
            if db: d=np.clip(dose*(1+s*h),*db); g=max(g,score(t,d,c,base,pool)-v)
            for i in range(n):
                for j in range(i+1,n+1):
                    for sc in (win[1]-win[0],max(t[i],1.),max(t[j-1],1.)):
                        q=np.array(t,float); q[i:j]+=s*h*sc
                        if q[0]>=win[0] and q[-1]<=win[1] and (n<2 or np.diff(q).min()>=gap*(1-1e-9)): g=max(g,score(q,dose,c,base,pool)-v)
    return v,g
for nm in (sys.argv[2].split(",") if len(sys.argv)>2 else CS):
    win,n,gap,c,base,pool,db=CS[nm]; bv,bd,bt=grid(win,n,gap,c,base,pool,db); tol=.01 if c=="D" else .01*abs(bv); sg=1 if c in "DE" else -1; V=[];ok=[];bad=0;notloc=[];dis=0;worse=0;t0=time.time()
    for s in range(int(sys.argv[1])):
        rs=np.random.default_rng(s)
        while 1:
            ts=np.sort(rs.uniform(max(win[0],1.),min(win[1],1500.),n))
            if n<2 or np.diff(ts).min()>=max(gap,1.): break
        C=lambda d:m.concentrations({"O3":d,"D":15.,"M":1000.}); E=lambda t:aquakin.Experiment(C(50.),t,sigma=1.,observed_species=["O3"])
        try: q=aquakin.optimize_experiment(r,E(ts),FP,criterion=c,time_bounds=win,min_spacing=gap,base=[E(np.array(B))] if base else None,initial_bounds={"O3":db} if db else None,free_ic=aquakin.FreeICConfig(["D"]) if pool and not base else None)
        except Exception as e: V.append(np.nan); ok.append(False); print("  raised",s,str(e)[:100].replace("\n"," ")); continue
        x=q.experiments[0]; T=np.asarray(x.t_obs); d=float(x.C0[m.species_index["O3"]]); v,g=gain(T,d,win,gap,c,base,pool,db); V.append(sg*q.value); ok.append(q.success)
        if abs(v-sg*q.value)>1e-3*max(1,abs(v)): dis+=1; print("  disagree",v,q.value)
        if T[0]<win[0]-1e-9*win[1] or T[-1]>win[1]*(1+1e-9) or (n>1 and np.diff(T).min()<gap*(1-1e-6)): bad+=1; print("  infeasible",T)
        if sg*q.value<sg*q.initial_value-1e-9*abs(q.initial_value): worse+=1
        if q.success and g>(.01 if c=="D" else .01*abs(v)): notloc.append((s,round(sg*q.value,5),round(g,5),np.round(T,1).tolist(),round(d,1)))
        if time.time()-t0>200: break
    V=np.array(V); ok=np.array(ok); lo=~(V>=bv-tol); np.save(f"v_{nm}_{tree}.npy",V)
    print(f"{nm:9s}{c:11s} reachable {bv:.6g} (dose {bd:g}, {np.round(bt,1).tolist()}) best found {np.nanmax(V):.6g} | n={len(V)} short >1% {lo.sum()} with success {(lo&ok).sum()}; not ok {(~ok).sum()}; infeasible {bad}; worse than start {worse}; criterion disagrees {dis}; success but a small move gains >1%: {len(notloc)} {notloc[:2]} | {np.round(np.sort(V),4 if c!='A' else 7).tolist()} {time.time()-t0:.0f}s",flush=True)
