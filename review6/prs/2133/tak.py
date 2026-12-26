"""Takacs clarifier edited (feed_layer, tss_factors, n_layers, X_threshold, species) between solves against a plant built that way: solve, steady state; on a day and an hour plant; and timings."""
import warnings,numpy as np,jax.numpy as jnp,aquakin,time,dataclasses,sys
from aquakin.plant import *; warnings.simplefilter('ignore'); print(aquakin.__file__); a=aquakin.load_model('asm1'); PS=['XI','XS','XB_H','XB_A','XP','XND']; TF={'XI':.75,'XS':.75,'XB_H':.75,'XB_A':.75,'XP':.75,'XND':0.}
F={"SS": 60.0, "XS": 400.0, "XI":900., "XB_H": 1300.0, "XB_A": 90.0, "SNO": 5.0, "SNH": 30.0,"SALK": 7.0}
import inspect; from aquakin.plant import TakacsClarifier
SP=dict(TakacsClarifier.__dataclass_fields__['settling_params'].default_factory())
def mk(h=False,**k):
    c=24. if h else 1.; p=Plant('w',time_unit='h' if h else 'd'); s=dict(particulate_species=PS,tss_factors=dict(TF),area=1500.,height=4.,underflow_Q=6000./c,n_layers=10,feed_layer=5,interface_flux='takacs'); s.update(k); p.add_unit(TakacsClarifier('cl',a,**{x:y for x,y in s.items()})); p.add_influent('feed',a.influent(F,Q=16000./c),to='cl.'+p.units['cl'].input_ports[0]); return p
def out(p,h=False): c=24. if h else 1.; s=p.solve((0.,.2*c),t_eval=jnp.array([0.,.1,.2])*c); return np.asarray(s.state)
E={'feed_layer':dict(feed_layer=3),'tss_factors':dict(tss_factors={**TF,'XI':.9,'XB_H':.5}),'n_layers':dict(n_layers=7),'n_layers+feed':dict(n_layers=5,feed_layer=2),'X_threshold':dict(settling_params={**SP,'X_threshold':300.}),'v0':dict(settling_params={**SP,'v0':300.}),'species':dict(particulate_species=PS[:5],tss_factors={k:.75 for k in PS[:5]}),'per unit':dict(tss_factors_per_model_unit=True)}
for h in (False,True):
    b=out(mk(h),h)
    for n,k in E.items():
        try:
            p=mk(h); out(p,h); [setattr(p.units['cl'],x,y) for x,y in k.items()]; x=out(p,h); f=out(mk(h,**k),h); r='equal to a plant built so' if x.shape==f.shape and np.array_equal(x,f) else f'DIFFERS {np.nanmax(np.abs(x-f)/np.maximum(1,abs(f))) if x.shape==f.shape else (x.shape,f.shape)}'; r+=' | moved' if x.shape!=b.shape or not np.allclose(x,b) else ' | same as unedited'
            [setattr(p.units['cl'],q,getattr(mk(h).units['cl'],q)) for q in k]; r+=' | undone: '+str(np.array_equal(out(p,h),b))
        except Exception as e: r=type(e).__name__+' '+str(e)[:160]
        print('hour' if h else 'day ',n,r,flush=True)
def g(k,v):
    p=mk(); out(p); getattr(p.units['cl'],k[0])[k[1]]=v; x=out(p); kk=dict(getattr(mk().units['cl'],k[0])); kk[k[1]]=v; print('in place',k,'equal' if np.array_equal(x,out(mk(**{k[0]:kk}))) else 'DIFFERS')
g(('tss_factors','XI'),.9); g(('settling_params','X_threshold'),300.); print('module default untouched',dict(TakacsClarifier.__dataclass_fields__['settling_params'].default_factory())==SP)
