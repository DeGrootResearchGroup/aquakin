"""feed -> aerated tank -> Takacs clarifier -> waste to a thickener, the rest returned. One model written in g/m3, kg/m3, mg/m3 and mg/L; ASM1, ASM2d and a model that extends ASM1 with a particulate.
RIGHT: every figure of the g/m3 plant (its thickener underflow holds 7 % solids: 70 000 g/m3)."""
import warnings
import sys,json,copy,re,numpy as np,jax.numpy as jnp,aquakin; from aquakin import *; from aquakin.plant import *; from aquakin.plant import Plant; from aquakin.plant.influent import InfluentSeries
from aquakin.schema.loader import shipped_model_data
TREE=aquakin.__file__.split('/')[-3]; sys.path.append(aquakin.__file__.rsplit('/',2)[0]); from tests.model_variants import compiled,with_amounts_in_smaller_units
from aquakin.utils.unit_convert import conversion_factor as cf
FX=aquakin.__file__.rsplit('/',2)[0]+'/tests/fixtures/asm1_kg_cod_fractions_per_kg.yaml'
def perL(d):
    o=copy.deepcopy(d); s=json.dumps(o); s=re.sub(r'g(_?[A-Za-z0-9]*)/m3',lambda m:'mg'+m.group(1)+'/L',s); o=json.loads(s); o['model']['name']+='_mgL'; return o
def ext(d):
    o=copy.deepcopy(d); o['model']['name']='asm1_ext'; n=copy.deepcopy(next(x for x in o['species'] if x['name']=='XI')); n['name']='XNEW'; n['description']='new'; o['species'].append(n); return o
d1,d2=shipped_model_data('asm1'),shipped_model_data('asm2d'); V={'asm1':[('g',d1),('kg',FX),('mg/m3',with_amounts_in_smaller_units(d1)),('mg/L',perL(d1))],'asm2d':[('g',d2),('mg/m3',with_amounts_in_smaller_units(d2)),('mg/L',perL(d2))],'ext':[('g',ext(d1)),('mg/m3',with_amounts_in_smaller_units(ext(d1))),('mg/L',perL(ext(d1)))]}
def kg(d):
    o=copy.deepcopy(d); t=re.sub(r'(?<![a-zA-Z])g(?=_|/m3|[A-Z])',lambda m:'kg',json.dumps(o)); o=json.loads(t); o['model']['name']+='_kg'; return o
V['kg1']=[('g',with_amounts_in_smaller_units(kg(d1))),('kg',kg(d1))]; V['kg2']=[('g',with_amounts_in_smaller_units(kg(d2))),('kg',kg(d2))]
def run(g,m,hint=None):
    cv=np.array([cf(g.species_units[s],m.species_units[s]) for s in g.species]); so='SO2' if 'SO2' in g.species_index else 'SO'
    P=Plant('w',time_unit='d'); P.add_unit(CSTRUnit('a',m,volume=2000.,input_port_names=['in','ras'],conditions={'T':293.15},aeration=Aeration(kla=200.,species=so,do_sat=8.*cv[g.species_index[so]])))
    k=HK(m,lambda:TakacsClarifier('x',m,area=600.,height=4.,underflow_Q=5000.)); k2=HK(m,lambda:IdealThickener('x',m,target_tss_percent=7.)); P.add_unit(TakacsClarifier('cl',m,area=600.,height=4.,underflow_Q=5000.,**k)); P.add_unit(SetpointSplitter('sp',m,{'waste':100.},remainder_port='ras')); P.add_unit(IdealThickener('th',m,target_tss_percent=7.,**k2))
    P.connect('a','cl'); P.connect('cl.underflow','sp'); P.connect('sp.ras','a.ras'); P.connect('sp.waste','th')
    C=np.asarray(g.default_concentrations()).copy(); 
    if 'XNEW' in g.species_index: C[g.species_index['XNEW']]=40.
    P.add_influent('feed',InfluentSeries.constant(m,{s:float(v) for s,v in zip(g.species,C*cv*(.3 if 'kg' not in m.name else 3e-4))},Q=4000.),to='a.in'); P.register_stream('effluent','cl.overflow'); P.register_stream('wastage','sp.waste')
    s=P.solve((0.,3.),t_eval=jnp.array([0.,1.,2.,3.]),rtol=1e-8); o={}
    for q in('cl.overflow','cl.underflow','th.underflow','th.overflow'):
        x=P.stream(s,q); o[q+'.Q']=np.asarray(x.Q); 
        for i,n in enumerate(g.species): o[q+'.'+n]=np.asarray(x.C)[:,i]/cv[i]
        if hasattr(x,'reading'): o[q+'.TSS']=np.asarray(x.reading('TSS'))
    e=P.evaluate(s,settings=EvaluationSettings(channels=('TN','COD'))); o['prod']=np.array([e.sludge.get('production') or np.nan,e.sludge.get('SRT') or np.nan]); return o,[str(z) for z in P.check().warnings]
def HK(m,make):
    try: make(); return {}
    except Exception as e:
        h=str(e); t=re.search(r'pass (.*?)\.?$',h,re.S)
        if HK.said<4: print('  hint:',h[:700]); HK.said+=1
        return eval('dict('+t.group(1).rstrip('. ')+')',{'np':np,'array':np.array})
HK.said=0
with warnings.catch_warnings(record=True) as W:
    warnings.simplefilter('always')
    for n,L in V.items():
        if len(sys.argv)>1 and n not in sys.argv[1:]: continue
        R=None
        for u,d in L:
            try: m=aquakin.load_model_from_file(d) if isinstance(d,str) else compiled(d)
            except Exception as e: print(TREE,n,u,'LOAD',str(e)[-200:]); continue
            if R is None: g=m
            try: o,ck=run(g,m)
            except Exception as e: print(TREE,n,u,type(e).__name__,str(e)[:300]); continue
            if R is None: R=o; print(TREE,n,u,{k:np.round(o[k][-1],3) for k in o if k.endswith('.Q') or k.endswith('TSS')},'prod,SRT',np.round(o['prod'],4),ck); continue
            b={k:float(np.max(abs(o[k]-R[k])/np.maximum(abs(R[k]),1e-3))) for k in R}; w=sorted(b,key=b.get)[-3:]; print(TREE,n,u,'largest differences from g/m3:',{k:f'{b[k]:.1e}' for k in w},'prod,SRT',np.round(o['prod'],4),ck[:1],flush=True)
print('warnings',{str(w.message)[:160] for w in W if 'x64' not in str(w.message)})
