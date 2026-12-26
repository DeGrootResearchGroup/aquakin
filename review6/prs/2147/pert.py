"""How often optimize_experiment ends below the reachable optimum when start, window, spacing, dose and rates move by 1e-12 to 1e-6 (relative).
usage: pert.py <repeats> <case,...> ; first run of each case is undisturbed."""
import sys,time,warnings,aquakin,numpy as np,os,ref
from collections import Counter
warnings.simplefilter("ignore"); print(aquakin.__file__,os.environ.get("XLA_FLAGS",""))
R=np.load("ref.npz"); m=aquakin.load_model_from_file("/tmp/claude-0/s/258095737608/scratchpad/pr/main/examples/ozone_demand.yaml"); r=aquakin.BatchReactor(m,m.default_conditions()); p0=np.asarray(m.default_parameters())
O=aquakin.optimize_experiment; N=int(sys.argv[1]); limit=float(sys.argv[3]) if len(sys.argv)>3 else 110
for nm in (sys.argv[2].split(",") if len(sys.argv)>2 else ["w0","w1","w2","w3"]):
    win,st,gap,c,least=ref.CASES[nm]; best=float(R[nm]); tol=.01 if c=="D" else .01*best; res=[]; t0=time.time()
    for s in range(N):
        g=np.random.default_rng(s); e=lambda x:np.asarray(x,float)*(1+(0 if s==0 else 1)*np.asarray(10.**g.uniform(-12,-6,np.shape(x)))*g.choice([-1,1],np.shape(x)))
        w=(float(e(win[0])),float(e(win[1])) if s%5==4 else win[1]); ts=np.maximum(e(np.linspace(*st)),w[0]); C0=m.concentrations({"O3":float(e(50.)),"D":float(e(15.)),"M":float(e(1000.))}); gp=float(e(gap)); p=e(p0)
        try:
            q=O(r,aquakin.Experiment(C0,ts,sigma=1.,observed_species=["O3"]),["fast.k1","slow.k2"],criterion=c,time_bounds=w,min_spacing=gp,initial_bounds={"O3":(20.,150.)},params=p)
            x=q.experiments[0]; T=np.asarray(x.t_obs); d=float(x.C0[m.species_index["O3"]]); res.append((q.value,q.success,q.n_iter,T,d,w,gp,s))
        except Exception as ex: res.append((np.nan,False,0,None,None,w,gp,s)); print("   seed",s,type(ex).__name__,str(ex)[:120])
        if time.time()-t0>limit: break
    v=np.array([x[0] for x in res]); ok=np.array([x[1] for x in res]); low=~(v>=best-tol); below=~(v>least)
    t0s=np.array([x[3] is not None and x[3][0]<1e-6*win[1] for x in res]); dis=np.array([x[3] is not None and np.diff(x[3]).min()<x[6]*(1-1e-6) for x in res]); short=np.array([x[3] is not None for x in res])&(v<best-.05)
    print(f"  >0.05 short {short.sum()} at {sorted(np.round(v[short],2).tolist())}, success among them {(short&ok).sum()}, sample at t=0 among them {(short&t0s).sum()} (all runs {t0s.sum()}); raised {np.isnan(v).sum()}; out of order or too close {dis.sum()}")
    print(f"{nm} {c} n={len(res)} reachable {best:.4f} | short of it by >1 %: {low.sum()}, of those success=True: {(low&ok).sum()} | fails the test's bound {least}: {below.sum()} | success False {(~ok).sum()} | values {dict(sorted(Counter(np.round(v,2).tolist()).items()))} undisturbed {v[0]:.4f} {time.time()-t0:.0f}s",flush=True)
    seen={}
    for x in res:
        k=(round(x[0],2),x[1])
        if x[3] is not None and k not in seen:
            seen[k]=1; val,gain=ref.local(x[3],x[4],x[5],x[6],c); print(f"     value {x[0]:.4f} (mine {val:.4f}) success {x[1]} it {x[2]} seed {x[7]}: gain within a small move {gain:.3g}{'   NOT A LOCAL OPTIMUM' if gain>(1e-3 if c=='D' else 1e-3*best) else ''}  dose {x[4]:.1f} times {np.round(x[3],1).tolist()}",flush=True)
