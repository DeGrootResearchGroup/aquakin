"""One physical tank (1000 m3, X->A->B, 1/d), the same feed (varying flow and strength) at the same uneven moments, on d, h, min and s clocks and in five concentration units.
RIGHT: the load is my own trapezoid of Q[m3/d]*C over days, in kg/d (g and kg models) or the model's mass unit per day; the same on every clock."""
import warnings; warnings.simplefilter('ignore')
import os,sys,numpy as np,jax,jax.numpy as jnp,aquakin
from aquakin.plant import *; from aquakin.plant.influent import InfluentSeries
try: from aquakin.plant.performance import Limit,EvaluationSettings
except ImportError: pass
TREE=aquakin.__file__.split('/')[-3]; print(TREE)
Y="""
model: {name: tiny, version: "1.0", description: tiny, references: []}
species:
  - {name: A, description: a, units: %(u)s, default_concentration: 1.0, phase: soluble%(c)s}
  - {name: B, description: b, units: %(u)s, default_concentration: 0.0, phase: soluble%(c)s}
  - {name: X, description: x, units: %(u)s, default_concentration: 2.0, phase: particulate%(c)s}
  - {name: N, description: n, units: %(v)s, default_concentration: 1.0, phase: soluble%(e)s}
conditions:
  - {name: T, description: t, units: K, default: 293.15}
reactions:
  - {name: r1, description: d, rate: "k * [A]", parameters: {k: {value: 2.0, units: "d-1", bounds: [0.0, 1000.0]}}, stoichiometry: {A: -1, B: 1}}
  - {name: r2, description: h, rate: "kh * [X]", parameters: {kh: {value: 0.5, units: "d-1", bounds: [0.0, 1000.0]}}, stoichiometry: {X: -1, A: 1}}
"""
def model(u,cod=True,v='kg/m3'):
    f=f"tmp/{TREE}_{(u+v+str(cod)).replace('/','_')}.yaml"; open(f,'w').write(Y%dict(u=u,v=v,c=', composition: {COD: 1.0}' if cod else '',e=', composition: {}' if cod else '')); m=aquakin.load_model(f) if not hasattr(aquakin,'load_model_from_file') else aquakin.load_model_from_file(f); return m
PER={'d':1.,'h':24.,'min':1440.,'s':86400.}
TD=np.array([0.,.1,.5,.6,1.3,2.,2.1,3.7,4.])
F=np.linspace(0,4,41); QF=2000*(1+.5*np.sin(2*np.pi*F/3)); AF=1+.6*np.cos(2*np.pi*F/2)
def plant(m,c,scale=1.):
    p=Plant('w',time_unit=c); k=PER[c or 'd']; p.add_unit(CSTRUnit('t',m,volume=1000.,input_port_names=['in'],conditions={'T':293.15})); 
    C=np.stack([100*scale*AF if s=='A' else 200*scale*AF if s=='X' else .03*AF if s=='N' else 0*AF for s in m.species],1)
    p.add_influent('feed',InfluentSeries(t=jnp.asarray(F),Q=jnp.asarray(QF),C=jnp.asarray(C),model=m),to='t.in'); p.register_stream('effluent','t.out'); return p
def solve(p,c,**kw): k=PER[c or 'd']; y=p.initial_state(); return p.solve((0.,4*k),t_eval=jnp.asarray(TD*k),rtol=1e-9,atol=1e-10,**kw)
def mine(p,s,c,ch,stream='effluent'):
    st=p.stream(s,stream); q=np.asarray(st.Q)*PER[c or 'd']; v=sum(w*np.asarray(st.C_named(n)) for n,w in ch.items()); return np.trapezoid(q*v,TD)/4.
if __name__=='__main__':
    for u,sc in(('g/m3',1.),('kg/m3',1e-3),('mg/L',1.),('mg/m3',1e3),('mol/m3',.03)):
        cod=u!='mol/m3'; m=model(u,cod)
        for c in('d','h','min','s'):
            p=plant(m,c,sc); s=solve(p,c); r=mine(p,s,c,{'A':1.}); 
            ch=['A','X','S = 0.5*[A] + 0.5*[X]','M = [A] + [N]','Q']+(['COD'] if cod else [])
            ev=p.evaluate(s,settings=EvaluationSettings(channels=tuple(ch))); f=lambda k:(round(ev.effluent[k]['load'],5) if ev.effluent[k]['load'] is not None else None,ev.effluent[k]['load_unit'],'mean',round(ev.effluent[k]['mean'],6),ev.effluent[k]['unit'])
            print(f'{u:7}{c or None:4} own Q*C_A per day {r:.5f} own sum {mine(p,s,c,dict(A=.5,X=.5)):.4f} |',{k:f(k) for k in ev.effluent},'|',[n for n in ev.notes if 'load' in n],flush=True)
            if c in 'dh':
                for l in (Limit('effluent','A',r/1000*1.001 if u=='g/m3' else r*1.001,basis='load'),Limit('effluent','A',r/1000*.999 if u=='g/m3' else r*.999,basis='load')):
                    try: e=p.evaluate(s,settings=EvaluationSettings(channels=('A',),limits=(l,))); print('     limit at',round(l.max,4),'->',[(round(x.value,4),x.unit,x.passed) for x in e.compliance],e.compliant)
                    except Exception as x: print('     limit ->',type(x).__name__,str(x)[:150])
