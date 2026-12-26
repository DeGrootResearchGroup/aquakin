import warnings,time,traceback,numpy as np,aquakin,jax.numpy as jnp,sys
from aquakin.plant import *
from aquakin.plant.digester import ADM1DigesterUnit
from aquakin.core.methanogens import methane_producers,_growth_at
def T(f):
    print('=====',f.__name__,flush=True); t=time.time()
    try: f()
    except Exception: traceback.print_exc(limit=5)
    print('   [%.1fs]'%(time.time()-t),flush=True)
def dig(m,Q,V=3400.,feed=None,n=1,conditions=None):
    p=Plant('d',time_unit='d')
    prev=None
    p.add_unit(MixerUnit('feedmix',['a'],m))
    for i in range(n):
        p.add_unit(ADM1DigesterUnit(name=f'd{i}',model=m,volume=V))
    p.add_influent('sludge',InfluentSeries.constant(m,Q=Q,**feed),to='feedmix.a')
    p.connect('feedmix','d0')
    for i in range(1,n): p.connect(f'd{i-1}',f'd{i}')
    return p
F=dict(S_su=0.01,S_aa=0.001,S_fa=0.001,S_va=.001,S_bu=.001,S_pro=.001,S_ac=.001,S_IC=0.04,S_IN=0.01,S_I=0.02,X_c=2.0,X_ch=5.0,X_pr=20.0,X_li=5.0,X_I=25.0,S_cat=0.04,S_an=0.02)
def run(p,m,label,how=('steady_state','rtss'),dyn=300.):
    par=p.default_parameters(); unit='d0'
    out={}
    for h in how:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            try:
                r=p.steady_state() if h=='steady_state' else p.run_to_steady_state()
                y=r.state if hasattr(r,'state') else r.y
            except Exception as e: print(label,h,'EXC',type(e).__name__,str(e)[:300]); continue
        s=p._split_state(jnp.asarray(y))
        for u in [u for u in p._unit_order if u!='feedmix']:
            C=s[u][:m.n_species]; print(label,h,u,'conv',getattr(r,'converged',None),{k:round(float(C[m.species_index[k]]),4) for k in SHOW if k in m.species_index})
        print('    WARN',[ (x.category.__name__,str(x.message)[:260]) for x in w])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        sol=p.solve(t_span=(0,dyn),t_eval=jnp.asarray([dyn/2,dyn]))
    for u in [u for u in p._unit_order if u!='feedmix']:
        s=p._split_state(jnp.asarray(sol.state[-1])); C=s[u][:m.n_species]; print(label,'dyn',u,{k:round(float(C[m.species_index[k]]),4) for k in SHOW if k in m.species_index},[x.category.__name__ for x in w])
SHOW=['X_ac','X_h2','X_su','X_pro','S_ac','S_pro','S_gas_ch4']
if __name__=='__main__':
    m=aquakin.load_model('adm1')
    print([p.name for p in methane_producers(m)])
    p=dig(m,170.,feed=F)
    def healthy(): run(dig(m,170.,feed=F),m,'HRT20')
    def edge():
        for hrt in (8,6,5,4): run(dig(m,3400./hrt,feed=F),m,f'HRT{hrt}',dyn=20.*hrt+100)
    def sour(): 
        f=dict(F,X_pr=1.0,X_ch=24.0,S_IN=0.002,S_IC=0.005,S_cat=0.005,S_an=0.0); run(dig(m,170.,feed=f),m,'sour')
    for f in (healthy,edge,sour): T(f)
