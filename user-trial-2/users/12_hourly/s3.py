from common import *
import time,sys
d,_=load(); mf=mean_feed(d); hod=np.arange(240)%24
def pvec(p,par):
    v=p.default_parameters()
    for k,x in (par or {}).items(): v=v.at[p.parameter_index(k)].set(x)
    return v
def run(aer,extra=(),wire=(),y0=None,verbose=True,reps=1,sub=4,par=None,**kw):
    dkw={k:kw.pop(k) for k in ('ratio','tkn','alk') if k in kw}
    ss=build(mean_feed(d,**dkw),aer,extra,wire,**kw); pr=pvec(ss,par); r=ss.steady_state(params=pr)
    p=build(series(d,0,reps=reps,**dkw),aer,extra,wire,**kw)
    t0=time.time(); pr=pvec(p,par)
    w=p.solve(t_span=(-10.*reps,0.),y0=r.state,params=pr,forward_fast=True)
    te=jnp.linspace(0.,239/24.,239*sub+1)
    s=p.solve(t_span=(0.,239/24.),t_eval=te,y0=w.state[-1],params=pr,forward_fast=True)
    return p,s,r,time.time()-t0
def rep(p,s):
    e=s.stream('effluent'); hh=slice(None,None,4)
    n=np.asarray(e.C_named('SNH')); b=s.C_named_many('basin',['SNH','SO','SALK','SNO','XB_A']); 
    f=lambda a:(round(float(a.min()),2),round(float(a.mean()),2),round(float(a.max()),2))
    print(' eff NH3 min/mean/max',f(n),'flow-wt',round(float((n*e.Q).sum()/e.Q.sum()),2),'peak h',float(s.t[n.argmax()]*24),'basin NH3',f(b['SNH']),'pk h',float(s.t[b['SNH'].argmax()]*24)%24)
    print(' h>4 (hourly samples)',int((n[hh]>4).sum()),'dailymax',[round(float(x.max()),2) for x in n[hh].reshape(10,24)],'hr of daily pk',[int(x.argmax()) for x in n[hh].reshape(10,24)], 'daily mean', [round(float(x.mean()),2) for x in n[hh].reshape(10,24)])
    print(' DO',f(b['SO']),'SALK',f(b['SALK']),'NO3',f(b['SNO']),'XBA',f(b['XB_A']),'effTSS',f(np.asarray(derived_TSS(e))))
if __name__=='__main__':
  for ideal in (False,True):
    for k in (350.,450.):
      p,s,r,dt=run(aquakin.Aeration(kla=k,**AIR),ideal=ideal); print('ideal',ideal,'kla',k,'s',round(dt)); rep(p,s)
