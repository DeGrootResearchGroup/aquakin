"""plant.check() on adm1-in-CSTR; the V_liq parameter set by hand; adm1 in an SBR against methanogen rates (transfer-free)."""
import warnings
import aquakin, jax.numpy as jnp, numpy as np
from aquakin.plant import *
from aquakin.plant import LayeredSettling
from f1 import m,iS
F=dict(X_ch=10.,X_pr=10.,X_li=5.,X_I=10.,S_cat=0.04,S_IC=0.04,S_IN=0.01)
p=aquakin.Plant('d',time_unit='d'); p.add_unit(aquakin.CSTRUnit('dig',m,volume=1000.,input_port_names=['feed'],conditions={'T':308.15}))
p.add_influent('feed',InfluentSeries.constant(m,Q=50.,base='zero',**F),to='dig.feed')
c=p.check(); print('check ok',c.ok); print(c)
P=p.default_parameters(); 
P=p.default_parameters({'adm1.V_liq':1000.}) if 0 else P.at[int(p._param_index('adm1.V_liq')) if hasattr(p,'_param_index') else m.param_index['V_liq']].set(1000.)
s=p.solve(t_span=(0,600),t_eval=jnp.array([0.,590.,600.]),params=P); print('CSTR 1000 m3 with V_liq=1000 set by hand: CH4',float(p.digester_gas(s).ch4[-1]))
h=1/24
ph=[SBRPhase('fill',2*h,feed=True,mixed=True),SBRPhase('react',18*h,mixed=True),SBRPhase('settle',2*h,settle=True),SBRPhase('decant',2*h,decant=True)]
p=aquakin.Plant('q',time_unit='d')
p.add_unit(SBRUnit('dig',m,ph,full_volume=1000.,feed_flow=600.,decant_flow=600.,settling=LayeredSettling(v0=100.,rh=.5) if False else __import__('aquakin.plant',fromlist=['x']).InterfaceSettling(v_settle=50.,area=200.),initial_fraction=.95,conditions={'T':308.15},feed='storage',storage_volume=200.))
p.add_influent('feed',InfluentSeries.constant(m,Q=50.,base='zero',**F),to='dig.feed')
with warnings.catch_warnings(record=True) as W:
    warnings.simplefilter('always')
    t=np.concatenate([[0.],np.linspace(60,64,193)])
    s=p.solve(t_span=(0,64),t_eval=jnp.asarray(t)); 
    g=p.digester_gas(s)
pl=p._params_for_unit('dig',s.params); S=np.asarray(m.compute_stoich(pl)); X=np.asarray(s.unit_state('dig'))
mk=[]
for x in X[1:]:
    r=np.asarray(m.rates(jnp.asarray(x[:m.n_species]),pl,{'T':jnp.array([308.15])},0)); c=S[:,iS['S_ch4']]; mk.append((c*(c>0))@r*x[m.n_species]/4)
print('SBR GOT mean CH4',np.trapezoid(np.asarray(g.ch4)[1:],t[1:])/4,'made by methanogens',np.trapezoid(mk,t[1:])/4,'COD fed/4',50*25/4,[str(w.message)[:150] for w in W])
try: print(p.evaluate(s).digester)
except Exception as e: print(type(e).__name__,str(e)[:200])
