"""Author's late starts: designs of the PR rescored with my own sensitivities (SciPy, variational equations), checked for order, spacing, window, and for small and large single moves that would improve them."""
src=open('timing.py').read().split("m,r,C=oz()")[0].replace("case=sys.argv[1]","case='x'"); exec(src); m,r,C=oz()
from scipy.integrate import solve_ivp
k1,k2=.01,2e-6; SPAN=(0.,7200.)
def sens(dose,t,D0=15.,M0=1000.):
    def f(t_,y):
        O,D,M,a1,b1,c1,a2,b2,c2=y; r1=k1*O*D; r2=k2*O*M
        dr1a=r1+k1*(a1*D+O*b1); dr2a=k2*(a1*M+O*c1); dr1b=k1*(a2*D+O*b2); dr2b=r2+k2*(a2*M+O*c2)
        return [-r1-r2,-r1,-r2,-dr1a-dr2a,-dr1a,-dr2a,-dr1b-dr2b,-dr1b,-dr2b]
    t=np.asarray(t,float); u,i=np.unique(t,return_inverse=True); s=solve_ivp(f,(0.,7200.),[dose,D0,M0]+[0]*6,method='LSODA',rtol=1e-11,atol=1e-12,t_eval=u); return s.y[[3,6]].T[i]
def crit(J,c):
    F=J.T@J; w=np.linalg.eigvalsh(F); return {'D':np.log(w).sum(),'A':(1/w).sum(),'E':w[0],'modified_E':w[-1]/w[0]}[c]
def best_move(t,d,c,gap,free,better):
    b=crit(sens(d,t),c); out=(0.,None); g=np.unique(np.r_[np.geomspace(.01,7200,160),np.linspace(0,1500,120)]); S=sens(d,g)
    for i in range(len(t)):
        o=np.delete(t,i); So=sens(d,o)
        for q,s in zip(g,S):
            if np.abs(o-q).min()>=gap: v=crit(np.r_[So,[s]],c); x=(v/b-1)*better if c!='D' else v-b; out=max(out,(float(x),f'sample {i} to {q:.1f}'),key=lambda z:z[0])
    if free:
        for f in (.9,.97,.99,1.01,1.03,1.1):
            q=float(np.clip(d*f,20,150)); v=crit(sens(q,t),c); x=(v/b-1)*better if c!='D' else v-b; out=max(out,(float(x),f'dose {q:.1f}'),key=lambda z:z[0])
    for h in (-20,-5,-1,1,5,20):
        for i in range(len(t)):
            for j in range(i+1,len(t)+1):
                q=t.copy(); q[i:j]+=h
                if q[0]>=0 and q[-1]<=7200 and np.diff(q).min()>=gap*(1-1e-9): v=crit(sens(d,q),c); x=(v/b-1)*better if c!='D' else v-b; out=max(out,(float(x),f'samples {i}..{j-1} by {h}'),key=lambda z:z[0])
    return b,out
late=7200-10*np.arange(7,-1,-1.); early=10.*np.arange(8.)
for c,bt in (('A',-1),('modified_E',-1),('E',1),('D',1)):
    for free in (False,True):
        for n,s in (('late',late),('early',early)):
            z=aquakin.optimize_experiment(r,E(C,s,**ob),fr,criterion=c,time_bounds=SPAN,min_spacing=10.,initial_bounds={'O3':(20.,150.)} if free else None); t=np.asarray(z.experiments[0].t_obs); d=float(z.experiments[0].C0[0]); b,mv=best_move(t,d,c,10.,free,bt)
            print(f"{tag} {c:10} dose {'free ' if free else 'fixed'} {n:5} value {z.value:.6g} mine {b:.6g} rel {abs(z.value/b-1):.0e} ok {z.success} valid {bool(t[0]>=0 and t[-1]<=7200 and np.diff(t).min()>=10*(1-1e-9))} dose {d:.1f} t {np.round(t,1).tolist()} | best further move {mv[0]:.2g} {mv[1]}",flush=True)
