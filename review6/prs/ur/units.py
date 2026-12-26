"""One activated sludge plant (2 tanks, clarifier, recycle, wastage), its model written in g, in mg (all amounts, or COD only), per hour; on day and hour plants; and mixed.
Every reported figure must be that of the g/m3, per-day plant."""
import warnings,sys,json,numpy as np,jax.numpy as jnp; warnings.simplefilter('ignore')
import aquakin; print(aquakin.__file__); from aquakin.plant import *; from aquakin.schema.loader import shipped_model_data
from tests.model_variants import compiled,with_amounts_in_smaller_units as mg,with_rates_on_another_clock as clk
from aquakin.utils.unit_convert import conversion_factor as cf
F={'asm1':dict(SS=70.,XS=200.,XI=50.,SI=30.,SNH=30.,SND=7.,XND=10.,XB_H=28.,SALK=7.)}
name=sys.argv[1] if len(sys.argv)>1 else 'asm1'; base=aquakin.load_model(name)
def feedvals():
    if name in F: return base.concentrations(F[name],base='zero')
    d=base.default_concentrations(); return d
def conv(m): return jnp.asarray([cf(base.species_units[s],m.species_units[s]) for s in base.species])
def plant(m1,m2,mc,mf,u):
    k=1. if u=='d' else 1/24.; T={'T':293.15}
    p=Plant('w',time_unit=u); O=lambda m:float(conv(m)[base.species_index[[s for s in ('SO','SO2') if s in base.species][0]]])
    a=lambda m,x:Aeration(kla=x*k,do_sat=8.*O(m),species=[z for z in ('SO','SO2') if z in base.species][0]) if x else None
    p.add_unit(CSTRUnit('a1',m1,1000.,['in','ras'],conditions=T)); p.add_unit(CSTRUnit('a2',m2,2000.,['in'],conditions=T,aeration=a(m2,200.)))
    p.add_unit(IdealClarifier('cl',mc,underflow_Q=6000.*k,**(dict(particulate_species=[x for x in base.species if x[0]=='X']) if name!='asm1' else {}))); p.add_unit(SetpointSplitter('sp',mc,output_port_flows={'was':80.*k},remainder_port='ras'))
    C=feedvals()*conv(mf); p.add_influent('feed',InfluentSeries(t=jnp.array([0.,100.]),Q=jnp.full(2,5000.*(1. if mf.time_unit=='d' else 1/24.)),C=jnp.stack([C,C]),model=mf),to='a1.in')
    p.connect('a1.out','a2.in'); p.connect('a2.out','cl.inlet'); p.connect('cl.underflow','sp.in'); p.connect('sp.ras','a1.ras'); p.register_stream('effluent','cl.overflow'); p.register_stream('wastage','sp.was'); p.register_stream('ras','sp.ras')
    return p
def flat(d,pre=''):
    o={}
    for k,v in (d.items() if isinstance(d,dict) else []):
        if isinstance(v,dict): o.update(flat(v,pre+k+'.'))
        elif isinstance(v,(int,float)) or hasattr(v,'dtype') and np.ndim(v)==0: o[pre+str(k)]=float(v)
    return o
def flatu(d,pre=''):
    o={}
    for k,v in d.items(): o.update(flatu(v,pre+k+'.') if isinstance(v,dict) else {pre+k:str(v)})
    return o
def figures(p,u):
    k=1. if u=='d' else 24.; te=jnp.linspace(0,10*k,41); out={}; s=p.solve((0,10*k),t_eval=te,rtol=1e-8)
    ev=p.evaluate(s,settings=aquakin.EvaluationSettings(indices=True)); 
    for part in ('effluent','influent','sludge','energy','indices','oxygen'):
        v=getattr(ev,part,None); out.update(flat(v if isinstance(v,dict) else {},part+'.')) if v is not None else None
    out['units']={a:b for a,b in flatu(getattr(ev,'units',{})).items()}
    out['notes']=[n[:140] for n in ev.notes]
    for lab,f in (('sludge_age',lambda:p.sludge_age(s)),('balance',lambda:p.mass_balance(s))):
        try:
            r=f(); d=vars(r) if hasattr(r,'__dict__') else {}; out.update(flat({a:(vars(b) if hasattr(b,'__dict__') else b) for a,b in d.items()},lab+'.'))
        except Exception as e: out[lab]=type(e).__name__+' '+str(e)[:150]
    try: out['eqi']=float(effluent_quality_index(p.stream(s,'effluent')))
    except Exception as e: out['eqi']=type(e).__name__+' '+str(e)[:150]
    return out
