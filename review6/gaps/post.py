"""plant.sample_posterior (one parameter) against quadrature of the closed-form posterior. One CSTR, constant feed: A(t)=D*Ain/(D+k)*(1-exp(-(D+k)t)).
Three cases: linear coordinate; log transform (density flat in log k, 'transformed'); log transform with a prior and prior_space='physical'; and sigma='estimate'."""
import sys
from gp import *
from aquakin import SamplerConfig,PriorConfig
print(aquakin.__file__)
p=aquakin.Plant('c',time_unit='d'); p.add_unit(aquakin.CSTRUnit('t1',m,100.,['in'],conditions={'T':293.15})); p.add_influent('feed',m.influent({'A':50.},Q=100.),to='t1.in'); p.register_stream('effluent','t1')
f=lambda k,t: 50/(1+k)*(1-np.exp(-(1+k)*t))
t=np.array([.2,.5,1.,2.]); sg=3.; obs=f(2.,t)+np.array([1.,-2.,2.5,1.])
K='decay2.r1.k'; g=np.linspace(.02,12,6001)
def quad(lp):
    l=np.array([lp(k) for k in g]); w=np.exp(l-l.max()); w/=w.sum(); mu=(w*g).sum(); c=np.cumsum(w); return mu,((w*(g-mu)**2).sum())**.5,*[g[np.searchsorted(c,q)] for q in (.05,.5,.95)]
ll=lambda k: -.5*(((obs-f(k,t))/sg)**2).sum()
def run(n,right,cfg=SamplerConfig(n_chains=4,n_draws=1500,n_warmup=300),space='transformed',**kw):
    r=p.calibrate(obs[:,None],t,[K],target='effluent',observed_channels=['A'],loss='nll',laplace=True,**{'sigma':sg,**kw}); s=p.sample_posterior(r,config=cfg,prior_space=space); x=np.asarray(s.params_named[K]); se=x.std()/s.ess_bulk[K]**.5
    print(n,'MAP',r.params_named[K],'GOT mean/std/q',np.round([x.mean(),x.std(),*np.quantile(x,[.05,.5,.95])],3),'RIGHT',np.round(right,3),'| z of mean',round((x.mean()-right[0])/se,2),'ESS',s.ess_bulk[K])
run('identity',quad(ll),transforms={K:'none'})
run('log, transformed',quad(lambda k: ll(k)-np.log(k)),transforms={K:'positive_log'})
run('log, physical',quad(ll),transforms={K:'positive_log'},space='physical')
