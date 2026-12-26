import sys,os,warnings,json,dataclasses
import numpy as np, jax.numpy as jnp, aquakin
from aquakin.plant import *
from aquakin.plant.bsm import *
OLD='pkg060' in aquakin.__file__
A=aquakin.load_model('asm1')
F={"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,"SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}
def flat(o,p=''):
    if dataclasses.is_dataclass(o): o={f.name:getattr(o,f.name) for f in dataclasses.fields(o)}
    if isinstance(o,dict):
        for k,v in o.items(): yield from flat(v,p+'/'+str(k))
    elif isinstance(o,(list,tuple)) and p.count('notes')==0:
        for i,v in enumerate(o): yield from flat(v,p+f'[{i}]')
    elif isinstance(o,(int,float)) or getattr(o,'ndim',9)==0: yield p,float(o)
    elif isinstance(o,(str,list,tuple)): yield p,str(o)
R={}
def case(n,f):
    try: R[n]=f()
    except Exception as e: R[n]={'ERR':f'{type(e).__name__}: {str(e)[:300]}'}
S=aquakin.EvaluationSettings
def bsm1():
    p=build_bsm1(A);p.add_influent('feed',A.influent(F,Q=18446.0));q=A.default_parameters()
    p.set_params if 0 else 0;ss=p.steady_state(params=q);e=p.evaluate(ss)
    return dict(flat(e))|{'SNH5':float(ss.unit_state('tank5')[A.species_index['SNH']]) if hasattr(ss,'unit_state') else -1}
def wk(k=24.,tu='h',setp=False,steady=False):
    plant=Plant('works',time_unit=tu)
    plant.add_unit(CSTRUnit("aeration",A,volume=3000.,input_port_names=["feed","ras"],conditions={"T":288.15},aeration=Aeration(do_setpoint=2.) if setp else Aeration(kla=200./k)))
    plant.add_unit(IdealClarifier("clarifier",A,underflow_Q=4100./k));plant.add_unit(SetpointSplitter("sludge_split",A,{"ras":4000./k},remainder_port="was"))
    C=dict(SI=30.,SS=70.,XI=50.,XS=200.,XB_H=30.,SND=7.,XND=10.,SALK=7.,SNH=f"30 + 10*sin(2*pi*t/{k} - 0.5)")
    plant.add_influent("feed",InfluentExpression(A,Q=f"{4000./k} + {1200./k}*sin(2*pi*t/{k})",composition=C),to="aeration.feed")
    for a,b in(("aeration","clarifier"),("clarifier.underflow","sludge_split"),("sludge_split.ras","aeration.ras")): plant.connect(a,b)
    for a,b in(("effluent","clarifier.overflow"),("wastage","sludge_split.was"),("ras","sludge_split.ras")): plant.register_stream(a,b)
    y=plant.steady_state()
    if steady: return dict(flat(plant.evaluate(y)))
    sol=plant.solve(t_span=(0.,2*k),t_eval=jnp.linspace(0.,2*k,193),y0=y.state)
    L=aquakin.Limit
    e=plant.evaluate(sol,settings=S(indices=True,limits=[L("effluent","SNH",4.,basis="mean"),L("effluent","Q",3900./k,basis="mean"),L("effluent","TSS",30.,basis="max"),L("effluent","SNH",4.,basis="percentile",q=95)]))
    r=dict(flat(e))
    try: r.update({'SRT/'+k:v for k,v in flat(sludge_metrics(plant,sol,reactors=['aeration'],substrate='BOD'))})
    except Exception as x: r['SRT']=str(x)[:200]
    return r
case('day',lambda:wk(1.,'d'));case('daysteady',lambda:wk(1.,'d',steady=True));case('hour',wk);case('hourDO',lambda:wk(setp=True));case('bsm1',bsm1)
json.dump(R,open('xv4_%s.json'%('old' if OLD else 'new'),'w'))
