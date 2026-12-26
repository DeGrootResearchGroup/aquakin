import warnings,numpy as np,aquakin,jax.numpy as jnp,time,traceback
from aquakin.plant import *
from aquakin.plant.digester import ADM1DigesterUnit
from aquakin.core.methanogens import _growth_at,methane_producers
from aquakin.utils.composition import composition_table
m=aquakin.load_model('adm1'); T=composition_table(m); ix=m.species_index
def plant(feed,Q=170.,V=3400.):
    p=Plant('d',time_unit='d'); p.add_unit(MixerUnit('mix',['a'],m)); p.add_unit(ADM1DigesterUnit(name='dig',model=m,volume=V))
    p.add_influent('f',InfluentSeries.constant(m,Q=Q,**feed),to='mix.a'); p.connect('mix','dig'); return p
def show(tag,p,y,w,feed):
    C=np.asarray(p._split_state(jnp.asarray(y))['dig'])[:m.n_species]
    liq=sum(T.get(s,{}).get('COD',0)*C[i] for i,s in enumerate(m.species) if m.species_phases.get(s)!='gas'); inn=sum(T[k].get('COD',0)*v for k,v in feed.items() if k in T)
    big={s:float(f'{C[ix[s]]:.3g}') for s in ('X_ac','X_h2','X_su','X_aa','X_fa','X_pro','S_ac','S_h2','S_pro','S_IN','S_gas_ch4','S_gas_h2')}
    xs=[C[ix[q.biomass]] for q in m.populations]
    print(tag,'COD in %.2f, to gas %.3f'%(inn,1-liq/inn),big,'X_h2/max %.2g'%(C[ix['X_h2']]/max(xs)))
    print('    WARN',[(x.category.__name__,str(x.message)[:900]) for x in w])
    return C
def ss(tag,feed,y0=None):
    t=time.time(); p=plant(feed)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always'); r=p.steady_state(y0=y0) if y0 is not None else p.steady_state()
    C=show(f'{tag} [{r.method} conv={r.converged}]',p,r.state,w,feed); print('   %.0fs'%(time.time()-t),flush=True); return p,r,C
base=dict(S_ac=20.,S_IC=0.1,S_IN=0.03,S_cat=0.28)
p,r,C=ss('acetate only',base)
# is the hydrogen-consumer root the stable one? seed X_h2 and run in time
y=p.state_from_named({'dig':{'X_h2':0.05}},base=r.state)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always'); s=p.solve(t_span=(0,600.),t_eval=jnp.asarray([600.]),y0=y)
show('  seeded X_h2 .05, 600 d',p,s.state[-1],w,base)
ss('  steady from seeded',base,y)
for f in (0.01,0.03,0.1):
    q=dict(base,S_ac=20*(1-f),S_su=20*f); ss(f'{f:.0%} sugar',q)
ss('acetate, no N recycle etc: vinegar + propionate 5%',dict(base,S_ac=19.,S_pro=1.))
