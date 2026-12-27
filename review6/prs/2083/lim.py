import warnings; warnings.simplefilter('ignore')
import os,numpy as np
from aquakin.plant.performance import Limit,check_limit
from scipy.integrate import quad
T=os.environ['TREE']
def L(**k): return Limit('effluent','SNH',**k)
def show(n,right,f):
    try: r=f(); print(f'{T:8s}{n:46s} RIGHT {right}  GOT {None if r.value is None else round(r.value,6)} passed {r.passed} over {None if r.time_over is None else round(r.time_over,5)} worst {r.worst_start} n {r.periods}')
    except Exception as e: print(f'{T:8s}{n:46s} RIGHT {right}  {type(e).__name__} {str(e)[:100]}')
rng=np.random.default_rng(1)
# period means with period edges off the saves: piecewise linear Q and C*Q
t=np.sort(np.r_[0,rng.uniform(0,30,40),30]); Q=100+30*np.sin(t); C=5+4*np.cos(t/3)
def pm(a,b,num,den):
    x=np.unique(np.r_[a,t[(t>a)&(t<b)],b]); return np.trapezoid(np.interp(x,t,num),x)/np.trapezoid(np.interp(x,t,den),x)
w=max(pm(a,a+7,Q*C,Q) for a in (0,7,14,21)); show('mean, 7 d periods, uneven saves',round(w,6),lambda:check_limit(t,Q,C,L(max=9.,period=7.)))
show('mean, no period',round(np.trapezoid(Q*C,t)/np.trapezoid(Q,t),6),lambda:check_limit(t,Q,C,L(max=9.)))
show('load, 7 d',round(max(pm(a,a+7,Q*C*1e-3,np.ones_like(t)) for a in (0,7,14,21)),6),lambda:check_limit(t,Q,C,L(max=1.,basis='load',period=7.),load_scale=1e-3))
# one saved time
show('steady: one time, mean','5 met',lambda:check_limit([0.],[100.],[5.],L(max=6.))); show('steady: time_above','1.0',lambda:check_limit([0.],[100.],[7.],L(max=6.,basis='time_above',allowed=.1))); show('steady: percentile','7',lambda:check_limit([0.],[100.],[7.],L(max=6.,basis='percentile',q=95.))); show('steady: no flow','None',lambda:check_limit([0.],[0.],[7.],L(max=6.))); show('steady: mean with period','5',lambda:check_limit([0.],[100.],[5.],L(max=6.,period=7.)))
# intermittent: flows 2 h a day with C=3, reads 50 between
t=np.linspace(0,10,10*48+1); f=(np.mod(t,1)>=.5)&(np.mod(t,1)<.583); Q=np.where(f,1000.,0.); C=np.where(f,3.,50.)
for n,k,r in (('max',dict(basis='max'),'3'),('mean 1 d',dict(period=1.),'3'),('95 pct',dict(basis='percentile',q=95.),'3'),('time_above',dict(basis='time_above',allowed=.0),'0'),('load max of day',dict(basis='load',period=1.),'about 250 (kg-scale 1)')): show('decants 2 h/d, reads 50 between: '+n,r,lambda:check_limit(t,Q,C,L(max=4.,**k)))
# never flows / one flowing sample / repeated times / seconds clock small flow
show('never flows','None',lambda:check_limit(t,0*t,C,L(max=4.))); Q1=np.where(np.arange(t.size)==100,1000.,0.); show('one flowing save: max','C there',lambda:check_limit(t,Q1,np.arange(t.size)*1.,L(max=4.,basis='max'))); show('one flowing save: percentile','100',lambda:check_limit(t,Q1,np.arange(t.size)*1.,L(max=4.,basis='percentile',q=90.))); show('one flowing save: time_above','1',lambda:check_limit(t,Q1,np.arange(t.size)*1.,L(max=4.,basis='time_above',allowed=.1)))
td=np.array([0.,1.,1.,2.,2.,3.]); show('repeated times, flow step at 1 and 2','2 (only 1..2 flows)',lambda:check_limit(td,[0.,0.,100.,100.,0.,0.],[9.,9.,2.,2.,9.,9.],L(max=4.))); show(' same, daily periods','2',lambda:check_limit(td,[0.,0.,100.,100.,0.,0.],[9.,9.,2.,2.,9.,9.],L(max=4.,period=1.))); show(' same, time_above','0',lambda:check_limit(td,[0.,0.,100.,100.,0.,0.],[9.,9.,2.,2.,9.,9.],L(max=4.,basis='time_above',allowed=0.)))
ts=np.linspace(0,864000,241); show('seconds clock, 1 L/s, period a day','5',lambda:check_limit(ts,0*ts+1e-3,0*ts+5,L(max=6.,period=86400.))); show('seconds clock, 1 mL/s','5',lambda:check_limit(ts,0*ts+1e-6,0*ts+5,L(max=6.,period=86400.)))
from aquakin.plant._constants import EPS_Q; print('EPS_Q',EPS_Q)
show('60 d of 30 (rounding)','5, 2 periods',lambda:check_limit(np.linspace(0,60,601)/3*3,np.ones(601),5*np.ones(601),L(max=6.,period=30.))); show('NaN free: Q limit on no flow','0 or None',lambda:check_limit(t,0*t,0*t,Limit('effluent','Q',max=5.)))
