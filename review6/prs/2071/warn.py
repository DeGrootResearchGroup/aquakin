"""The warning on grids over known profiles. Error = largest bound error over the right width. Following it: a grid of 11 points over the range it names, until silent."""
import warnings,re,numpy as np; from types import SimpleNamespace as N; from scipy.optimize import brentq; from aquakin.integrate.profile import _profile_result
SH={'quadratic, sd .1':lambda x:.5*((x-1)/.1)**2,'log-quadratic, sd .5 (linear grid)':lambda x:.5*(np.log(x)/.5)**2,'log-quadratic, sd 1.2':lambda x:.5*(np.log(x)/1.2)**2,'5 log(1+u2/5), heavy':lambda x:2.5*np.log1p(((x-1)/.1)**2/5),'quartic':lambda x:1.92*((x-1)/.2)**4,'one-sided: flat below 1':lambda x:np.where(x>1,.5*((x-1)/.1)**2,0.)}
def go(f,g,d=1.92):
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter('always'); p=_profile_result('k',np.asarray(g),[N(loss=float(f(x))) for x in g],d)
    w=[str(x.message) for x in W if 'too coarse' in str(x.message)]; return p.ci,w
def right(f):
    lo=next((None if f(1e-6)<1.92 else brentq(lambda x:f(x)-1.92,1e-6,1.) for _ in[0])); return lo,brentq(lambda x:f(x)-1.92,1.,50.)
rng=np.random.default_rng(0)
for n,f in SH.items():
    L,H=right(f); wd=H-(L if L is not None else 1.); st={}
    for _ in range(4000):
        k=rng.integers(4,25); lo=L if L is not None else 1.-wd; a=max(lo-rng.uniform(.0,6)*wd,1e-3); b=H+rng.uniform(0.02,6)*wd; g=np.linspace(a,b,k) if rng.random()<.5 else np.geomspace(a,b,k)
        ci,w=go(f,g); y=np.array([f(x) for x in g]); c=int(np.sum(y-y.min()<1.92)); e=[abs(q-r)/wd for q,r in zip(ci,(L,H)) if q is not None and r is not None]; er=max(e) if e else np.nan; key=('warns' if w else 'silent',min(c,6)); st.setdefault(key,[]).append(er)
        if w and rng.random()<.1:
            for it in range(1,7):
                s,t=map(float,re.search(r'between (\S+) and (\S+)\.$',w[0]).groups()); ci,w=go(f,np.linspace(s,t,11)); 
                if not w: break
            e2=[abs(q-r)/wd for q,r in zip(ci,(L,H)) if q is not None and r is not None]; st.setdefault(('followed',it if not w else 99),[]).append(max(e2) if e2 else np.nan)
    print(n,'| interval',L,round(H,3)); 
    for k in sorted(st): v=np.array(st[k]); v=v[np.isfinite(v)]; print('   ',k[0],{'followed':'rounds','warns':'points below','silent':'points below'}[k[0]],k[1],'n',len(st[k]),'error median/95%/max of width',np.round([np.median(v),np.percentile(v,95),v.max()],3) if v.size else 'no bound to compare')
print('clustered grid, 5 below, then far:',*[ (go(f,[.5e-1,.98,.99,1.,1.01,1.02,6.]),right(f)) for f in list(SH.values())[1:3]])
print('minimum at a hard edge:',go(lambda x:19.2*x*1.,np.linspace(0,1,5)),'fine',go(lambda x:19.2*x,np.linspace(0,.4,15)))
